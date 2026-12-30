// Capture the WebGL2 framebuffer using the same viewer and source-frame lookup as playback.
// All assets are fulfilled from the local export with networking disabled.
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require(process.env.SOCCER_PLAYWRIGHT_PACKAGE || 'playwright');
const {web, output, ids} = JSON.parse(fs.readFileSync(0, 'utf8'));
const origin = 'http://replay.invalid';

async function capture(browser) {
  const page = await browser.newPage({
    viewport: {width: 1500, height: 1000},
    deviceScaleFactor: 1,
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
      glState.ready && glState.anim && glState.pbrMesh &&
      glState.pitchTexReady && glState.pbrKitsReady === Object.keys(glState.pbrKits).length);
    await page.evaluate(() => {
      viewer.setView('orig');
      state.trailRadius = 0;
      motionState.enabled = true;
      motionState.style = 'pbr';
      document.getElementById('showPlayers').checked = true;
    });
    await page.waitForFunction(() => !state.drawPending);
    for (const [k, fid] of ids.entries()) {
      const data = await page.evaluate(async queue => {
        const fid = queue[0];
        const i = state.frameIndex.get(fid);
        if (i === undefined || i >= glState.anim.N) throw new Error('Unknown frame ' + fid);
        // A UI seek presents the full scene once and our capture immediately
        // renders it again. Use the exact playback slot directly, as in the
        // side/rear viewer. Still require the corresponding source to load.
        // The worker gets every nth frame, so prefetch this shard alone.
        for (const id of images.keys()) if (!queue.includes(id)) images.delete(id);
        for (const id of queue) {
          const frame = state.data.frames[state.frameIndex.get(id)];
          if (frame) loadImage(frame);
        }
        const item = images.get(fid);
        if (!item.loaded && !item.error) await new Promise(resolve => {
          item.image.addEventListener('load', resolve, {once: true});
          item.image.addEventListener('error', resolve, {once: true});
        });
        state.index = state.requested = i;
        const f = viewer.state.frame;
        const [w, h] = f.imageSize;
        const canvas = glState.canvas;
        if (!canvas.style.visibility || canvas.width !== w || canvas.height !== h) {
          // Preserve layout and the native framebuffer without compositing it
          // into a second, never inspected browser screenshot.
          canvas.style.cssText = `position:fixed;visibility:hidden;width:${w}px!important;height:${h}px!important;max-width:none;max-height:none;left:0;top:0`;
        }
        drawWorldWebGL();
        if (glState.gl.isContextLost() || glState.gl.getError() || canvas.width !== w || canvas.height !== h ||
            viewer.state.view !== 'orig' || f.frameId !== fid || !item.loaded) {
          throw new Error('Invalid WebGL capture for frame ' + f.frameId);
        }
        return canvas.toDataURL('image/jpeg', 0.98).split(',')[1];
      }, ids.slice(k, k + 5));
      if (errors.length) throw new Error('Replay resource or script error');
      const file = path.join(output, fid + '.jpg');
      fs.writeFileSync(file + '.tmp', Buffer.from(data, 'base64'));
      fs.renameSync(file + '.tmp', file);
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
