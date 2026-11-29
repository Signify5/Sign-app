'use strict';
// Runs the same page checks in Chrome and Microsoft Edge at several screen sizes, saves
// screenshots, and reports layout measurements. It reports faults and does not fix them.
// This is device emulation in desktop browsers, not real phones or tablets.
// Usage: node tests/e2e/devices.js [outDir]   (default outDir: _scratch/e2e-devices under the repo)
// Environment: CHROME_PATH, EDGE_PATH (optional), PYTHON (optional).

const fs = require('fs');
const path = require('path');
const { launchBrowser } = require('./cdp');
const { findBrowser } = require('./browsers');
const { buildSite, signPackFiles, serve, REPO } = require('./site');
const { runSuite } = require('./checks');

const SIZES = [
  { name: '320x568', width: 320, height: 568, dpr: 2, mobile: true, touch: true },
  { name: '390x844', width: 390, height: 844, dpr: 2, mobile: true, touch: true },
  { name: '768x1024', width: 768, height: 1024, dpr: 2, mobile: true, touch: true },
  { name: '844x390', width: 844, height: 390, dpr: 2, mobile: true, touch: true },
  { name: '1440x900', width: 1440, height: 900, dpr: 1, mobile: false, touch: false },
];

// Layout measurements, run in the page. Nothing here changes the page.
const PROBE = `(() => {
  const vw = document.documentElement.clientWidth, vh = window.innerHeight;
  const visible = e => {
    const cs = getComputedStyle(e), r = e.getBoundingClientRect();
    return cs.display !== 'none' && cs.visibility !== 'hidden' && +cs.opacity > 0 && r.width > 0 && r.height > 0;
  };
  const name = e => (e.id ? '#' + e.id : e.tagName.toLowerCase()) +
    (typeof e.className === 'string' && e.className.trim() ? '.' + e.className.trim().split(/\\s+/).join('.') : '');
  const rect = e => { const r = e.getBoundingClientRect(); return { l: r.left, t: r.top, r: r.right, b: r.bottom, w: r.width, h: r.height }; };
  const wide = [...document.querySelectorAll('body *')].filter(e => visible(e) && rect(e).r > vw + 1).slice(0, 12).map(name);
  const targets = [...document.querySelectorAll('button, a[href], input:not([type=hidden]), select, textarea')]
    .filter(visible).map(e => ({ n: name(e), w: Math.round(rect(e).w), h: Math.round(rect(e).h) }))
    .filter(t => t.w < 44 || t.h < 44).map(t => t.n + ' ' + t.w + 'x' + t.h);
  const controls = ['#mic', '#text', '#say button', '#speed', '#zoom', '#style', '#replay', '#tones .tone', '.views label', '#reload']
    .flatMap(sel => [...document.querySelectorAll(sel)]).filter(visible);
  const overlaps = [];
  for (let i = 0; i < controls.length; i++) for (let j = i + 1; j < controls.length; j++) {
    const a = rect(controls[i]), b = rect(controls[j]);
    const w = Math.min(a.r, b.r) - Math.max(a.l, b.l), h = Math.min(a.b, b.b) - Math.max(a.t, b.t);
    if (w > 1 && h > 1) overlaps.push(name(controls[i]) + ' / ' + name(controls[j]));
  }
  const fold = {};
  for (const sel of ['#text', '#mic', '#eng', '.credits']) {
    const e = document.querySelector(sel);
    if (e && visible(e)) fold[sel] = Math.round(rect(e).t) + (rect(e).t < vh ? ' (on screen)' : ' (below the fold)');
  }
  return { vw, vh, scrollW: document.documentElement.scrollWidth, overflowX: document.documentElement.scrollWidth > vw + 1,
    wide, smallTargets: targets, overlaps, fold };
})()`;

async function main() {
  const outDir = path.resolve(process.argv[2] || path.join(REPO, '_scratch', 'e2e-devices'));
  fs.mkdirSync(outDir, { recursive: true });
  const browsers = [];
  for (const kind of ['chrome', 'edge']) {
    try { browsers.push({ kind, exe: findBrowser(kind) }); } catch (err) { console.log(`skipping ${kind}: ${err.message}`); }
  }
  if (!browsers.length) { console.error('no browser found'); return 2; }

  const site = buildSite();
  const packFiles = signPackFiles(site.web);
  const server = await serve(site.web);
  const summary = [];
  try {
    for (const b of browsers) {
      const browser = await launchBrowser(b.exe);
      try {
        for (const size of SIZES) {
          const tag = `${b.kind}-${size.name}`;
          const probes = {};
          const shot = async (name, page) => {
            await page.screenshot(path.join(outDir, `${tag}-${name}.png`), { full: true });
            probes[name] = await page.evaluate(PROBE);
          };
          const results = await runSuite({
            cdp: browser.cdp, baseUrl: server.baseUrl, packFiles,
            viewport: size, touch: size.touch, shot,
          });
          summary.push({ browser: b.kind, size: size.name, results, probes });
          const failed = results.filter(r => !r.ok);
          console.log(`${tag}: ${results.length - failed.length}/${results.length} checks passed`);
          for (const r of failed) console.log(`   FAIL ${r.name}: ${r.detail}`);
        }
      } finally {
        await browser.close();
      }
    }
  } finally {
    await server.close();
    fs.rmSync(site.dir, { recursive: true, force: true });
  }
  fs.writeFileSync(path.join(outDir, 'summary.json'), JSON.stringify(summary, null, 2));
  console.log(`screenshots and summary.json written to ${outDir}`);
  return summary.some(s => s.results.some(r => !r.ok)) ? 1 : 0;
}

main().then(code => { process.exitCode = code; }, err => {
  console.error(err);
  process.exitCode = 2;
});
