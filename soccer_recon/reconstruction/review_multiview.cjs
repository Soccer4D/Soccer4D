// Isolated PBR framebuffer capture. The calibrated source camera and the export
// on disk are untouched. No server, external assets or UI screenshots.
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require(process.env.SOCCER_PLAYWRIGHT_PACKAGE || 'playwright');
const {web, output, size, jobs, views} = JSON.parse(fs.readFileSync(0, 'utf8'));
const origin = 'http://replay.invalid';

async function capture(browser) {
  const page = await browser.newPage({
    viewport: {width: 1500, height: 1000},
    offline: true,
    serviceWorkers: 'block',
  });
  const errors = [];
  page.on('pageerror', err => errors.push(err.message));
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    const rel = url.pathname === '/' ? 'index.html' : url.pathname.slice(1);
    if (url.origin !== origin || !/^(frames\/)?[\w.-]+$/.test(rel)) return route.abort();
    const file = path.join(web, rel);
    if (!fs.existsSync(file) || !fs.statSync(file).isFile()) {
      if (rel !== 'favicon.ico') errors.push('Missing ' + rel);
      return route.abort();
    }
    return route.fulfill({path: file});
  });
  try {
    await page.goto(origin + '/');
    await page.waitForFunction(() => window.viewer && viewer.motion.loaded && !state.pending &&
      glState.ready && glState.anim && glState.pbrMesh && glState.pitchTexReady &&
      glState.pbrKitsReady === Object.keys(glState.pbrKits).length);
    await page.evaluate(n => {
      const style = glState.canvas.style;
      style.cssText = 'position:fixed;left:0;top:0;max-width:none;max-height:none';
      for (const key of ['width', 'height']) style.setProperty(key, 2 * n + 'px', 'important');
      state.trailRadius = 0;
      state.view = 'side';
      state.follow = false;
      motionState.style = 'pbr';
      motionState.enabled = true;
      document.getElementById('showPlayers').checked = true;
    }, size);

    for (const [i, job] of jobs.entries()) {
      const result = await page.evaluate(({job, size, views}) => {
        // PBR uses the current playback slot and animation offsets directly.
        // Do not seek to a neighbouring observation when a linked ID changes.
        const j = state.frameIndex.get(job.frame_id);
        if (j === undefined || j >= glState.anim.N) throw new Error('Unknown frame ' + job.frame_id);
        state.index = state.requested = j;
        const actor = viewer.motion.players.find(p =>
          p.id === job.actor && (p.sourceId === undefined ? p.id : p.sourceId) === job.id);
        const {offsets, actorIdx} = glState.anim;
        const instances = actorIdx.subarray(offsets[j], offsets[j + 1]);
        if (viewer.state.frame.frameId !== job.frame_id || !actor ||
            !instances.some(k => motionState.data.meta.actors[k]?.id === job.actor)) {
          throw new Error('Missing animated player ' + job.id + ' at frame ' + job.frame_id);
        }
        motionState.actorId = String(actor.id);
        state.target = job.target;
        state.distance = job.distance;
        const canvas = glState.canvas;
        const tile = document.createElement('canvas');
        tile.width = tile.height = size;
        const ctx = tile.getContext('2d');
        const shoot = (turn, pitch) => {
          state.yaw = job.heading + turn;
          state.pitch = pitch;
          drawWorldWebGL();
          const gl = glState.gl;
          if (gl.isContextLost() || gl.getError() || canvas.width !== 2 * size || canvas.height !== 2 * size) {
            throw new Error('Invalid framebuffer for ' + job.id + ' at frame ' + job.frame_id);
          }
          ctx.drawImage(canvas, 0, 0, size, size);
          return tile.toDataURL('image/jpeg', 0.97).split(',')[1];
        };
        return {side: shoot(...views.side), rear: shoot(...views.rear)};
      }, {job, size, views});
      for (const key of ['side', 'rear']) {
        fs.writeFileSync(path.join(output, i + '_' + key + '.jpg'), Buffer.from(result[key], 'base64'));
      }
    }
    if (errors.length) throw new Error('Replay resource or script error');
  } catch (err) {
    throw new Error([err.message, ...errors.slice(0, 5)].join('\n'));
  }
}

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.SOCCER_CHROMIUM_EXECUTABLE || undefined,
    headless: true,
    args: ['--disable-background-networking', '--disable-dev-shm-usage', '--use-angle=swiftshader',
           '--enable-unsafe-swiftshader', '--host-resolver-rules=MAP * ~NOTFOUND'],
  });
  try {
    await capture(browser);
  } finally {
    await browser.close();
  }
})().catch(err => { console.error(err); process.exitCode = 1; });
