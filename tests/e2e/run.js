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
const { runSuite, runShortLandscape } = require('./checks');
const { runTelemetrySuite } = require('./telemetry');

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
    // Each check is printed as soon as it finishes, so a slow or stuck check shows up while the run is going.
    const onResult = r => console.log(`${r.ok ? 'PASS' : 'FAIL'}  ${r.name} (${r.ms} ms)${r.detail ? ': ' + r.detail : ''}`);
    results = await runSuite({ cdp: browser.cdp, baseUrl: server.baseUrl, packFiles, onResult });
    // runShortLandscape returns its result rather than calling onResult, so print it here too.
    const landscape = await runShortLandscape({ cdp: browser.cdp, baseUrl: server.baseUrl });
    onResult(landscape);
    results.push(landscape);
    // Builds its own two copies (with and without a collector) and a fake collector. See tests/e2e/telemetry.js.
    results = results.concat(await runTelemetrySuite({ cdp: browser.cdp, onResult }));
  } catch (err) {
    console.error(`setup failed: ${err.message}`);
    return 2;
  } finally {
    if (browser) await browser.close();
    if (server) await server.close();
    if (site) fs.rmSync(site.dir, { recursive: true, force: true });
  }

  // Every check was printed as it finished (with its detail), so only the count is printed here.
  const failed = results.filter(r => !r.ok).length;
  console.log(`${results.length - failed} of ${results.length} checks passed`);
  return failed ? 1 : 0;
}

main().then(code => { process.exitCode = code; }, err => {
  console.error(err);
  process.exitCode = 2;
});
