'use strict';
// End-to-end checks for the built site, in headless Chrome over the DevTools protocol.
// Usage: node tests/e2e/run.js
// Environment (all optional):
//   CHROME_PATH  path to the Chrome executable (otherwise searched for)
//   PYTHON       python used to build the site (default: python3 on Linux/macOS, python on Windows)
// Exit code: 0 when every check passes, 1 when a check fails, 2 when setup fails.

const fs = require('fs');
const { launchBrowser } = require('./cdp');
const { findBrowser } = require('./browsers');
const { buildSite, signPackFiles, serve } = require('./site');
const { runSuite } = require('./checks');

async function main() {
  let exe;
  try {
    exe = findBrowser('chrome');
  } catch (err) {
    console.error(`setup failed: ${err.message}`);
    return 2;
  }

  let site;
  let server;
  let browser;
  let results = [];
  try {
    site = buildSite();
    const packFiles = signPackFiles(site.web);
    server = await serve(site.web);
    console.log(`browser: ${exe}`);
    console.log(`site: ${server.baseUrl} (built into a temporary folder)`);
    browser = await launchBrowser(exe);
    results = await runSuite({ cdp: browser.cdp, baseUrl: server.baseUrl, packFiles });
  } catch (err) {
    console.error(`setup failed: ${err.message}`);
    return 2;
  } finally {
    if (browser) await browser.close();
    if (server) await server.close();
    if (site) fs.rmSync(site.dir, { recursive: true, force: true });
  }

  let failed = 0;
  for (const r of results) {
    if (!r.ok) failed += 1;
    const status = r.ok ? 'PASS' : 'FAIL';
    console.log(`${status}  ${r.name} (${r.ms} ms)${r.detail ? ': ' + r.detail : ''}`);
  }
  console.log(`${results.length - failed} of ${results.length} checks passed`);
  return failed ? 1 : 0;
}

main().then(code => { process.exitCode = code; }, err => {
  console.error(err);
  process.exitCode = 2;
});
