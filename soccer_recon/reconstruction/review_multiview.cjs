// Isolated PBR framebuffer capture. The calibrated source camera and the export
// on disk are untouched. No server, external assets or UI screenshots.
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require(process.env.SOCCER_PLAYWRIGHT_PACKAGE || 'playwright');
const {web, output, size, jobs, views, names} = JSON.parse(fs.readFileSync(0, 'utf8'));
const origin = 'http://replay.invalid';

// PBR vertices are convex combinations of 22 affine transforms of the rest
// position. Bound the rest mesh once. If every transformed sphere is fully
// outside one clip plane the entire mesh is outside, including every triangle.
function restRadius() {
  const buf = fs.readFileSync(path.join(web, 'smplx_pbr_mesh.bin'));
  const count = buf.readUInt32LE(4);
  let r2 = 0;
  for (let i = 0; i < count; i++) {
    const p = 16 + 12 * i;
    const x = buf.readFloatLE(p), y = buf.readFloatLE(p + 4), z = buf.readFloatLE(p + 8);
    if (!buf.readUInt32LE(16 + 36 * count + 4 * i)) return null; // zero skinning weights
    r2 = Math.max(r2, x*x + y*y + z*z);
  }
  return Math.sqrt(r2) + 0.01;
}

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
    await page.evaluate(({n, radius}) => {
      const style = glState.canvas.style;
      style.cssText = 'position:fixed;visibility:hidden;left:0;top:0;max-width:none;max-height:none';
      for (const key of ['width', 'height']) style.setProperty(key, 2 * n + 'px', 'important');
      state.trailRadius = 0;
      state.view = 'side';
      state.follow = false;
      motionState.style = 'pbr';
      motionState.enabled = true;
      document.getElementById('showPlayers').checked = true;
      const anim = glState.anim;
      // Filter only draw submissions. Keep the selected actor, every possible
      // occluder, all shadows and the original actor order. Never edit anim.
      const scratch = {
        N: anim.N, offsets: new Uint32Array(anim.N + 1),
        actorIdx: new Uint8Array(256), mats: new Float32Array(256 * 264),
      };
      window.drawReview = () => {
        if (!radius || typeof buildViewProjMatrix !== 'function') return drawWorldWebGL();
        const {viewProj: m} = buildViewProjMatrix(2 * n, 2 * n);
        const j = state.index;
        const start = anim.offsets[j], end = anim.offsets[j + 1];
        if (end - start > scratch.actorIdx.length) return drawWorldWebGL();
        const planes = [];
        for (const row of [0, 1]) for (const sign of [1, -1]) {
          planes.push([0, 4, 8, 12].map(col => m[col + 3] + sign * m[col + row]));
        }
        const a = anim.mats;
        const outside = (idx, [x, y, z, w]) => {
          const from = idx * 264;
          for (let i = from; i < from + 264; i += 12) {
            const d = x*a[i+3] + y*a[i+7] + z*a[i+11] + w;
            const dx = x*a[i] + y*a[i+4] + z*a[i+8];
            const dy = x*a[i+1] + y*a[i+5] + z*a[i+9];
            const dz = x*a[i+2] + y*a[i+6] + z*a[i+10];
            if (!(d + radius * Math.sqrt(dx*dx + dy*dy + dz*dz) < -0.01)) return false;
          }
          return true;
        };
        let count = 0;
        for (let idx = start; idx < end; idx++) {
          const actor = anim.actorIdx[idx];
          if (motionState.data.meta.actors[actor]?.id !== motionState.actorId &&
              planes.some(p => outside(idx, p))) continue;
          scratch.actorIdx[count] = actor;
          scratch.mats.set(a.subarray(idx * 264, (idx + 1) * 264), count * 264);
          count++;
        }
        scratch.offsets[j] = 0;
        scratch.offsets[j+1] = count;
        glState.anim = scratch;
        try { drawWorldWebGL(); } finally { glState.anim = anim; }
      };
    }, {n: size, radius: restRadius()});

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
          window.drawReview();
          const gl = glState.gl;
          if (gl.isContextLost() || gl.getError() || canvas.width !== 2 * size || canvas.height !== 2 * size) {
            throw new Error('Invalid framebuffer for ' + job.id + ' at frame ' + job.frame_id);
          }
          ctx.drawImage(canvas, 0, 0, size, size);
          return tile.toDataURL('image/jpeg', 0.97).split(',')[1];
        };
        return {side: shoot(...views.side), rear: shoot(...views.rear)};
      }, {job, size, views});
      if (errors.length) throw new Error('Replay resource or script error');
      for (const key of ['side', 'rear']) {
        const file = path.join(output, names ? names[i][key] : i + '_' + key + '.jpg');
        fs.writeFileSync(file + '.tmp', Buffer.from(result[key], 'base64'));
        fs.renameSync(file + '.tmp', file);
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
