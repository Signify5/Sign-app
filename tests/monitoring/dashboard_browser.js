'use strict';
// Opens the monitoring dashboard in headless Chrome, against the real Worker code (monitoring/src/worker.mjs) and a
// real SQLite database (through fake_d1.mjs). The database is filled with hostile text, sent through /collect the way
// a visitor's browser would send it. Then the dashboard is checked: the text shows as plain text, no script runs,
// the page's own Content-Security-Policy reports no violations, the token stays out of the URL and storage, and a
// wrong token is refused.
// Usage: node tests/monitoring/dashboard_browser.js   (needs Chrome, see tests/e2e/browsers.js; Python for SQLite)
// Exit code: 0 when every check passes, 1 when a check fails, 2 when setup fails.

const http = require('http');
const path = require('path');
const { pathToFileURL } = require('url');
const { launchBrowser, newPage, sleep } = require('../e2e/cdp');
const { findBrowser } = require('../e2e/browsers');

const REPO = path.resolve(__dirname, '..', '..');
const ORIGIN = 'https://signify5.github.io';
const TOKEN = 'dash-token-0123456789abcdef';
const WRONG = 'wrong-token-0000000000000000';

const HOSTILE = [
  '<img src=x onerror=window.__xss=1>',
  '<svg onload=window.__xss=2>',
  '</td><script>window.__xss=3</script>',
  '"><script>window.__xss=4</script>',
  '<iframe src=javascript:window.__xss=5></iframe>',
];

async function load() {
  const worker = await import(pathToFileURL(path.join(REPO, 'monitoring', 'src', 'worker.mjs')).href);
  const store = await import(pathToFileURL(path.join(REPO, 'monitoring', 'src', 'store.mjs')).href);
  const fake = await import(pathToFileURL(path.join(REPO, 'tests', 'monitoring', 'fake_d1.mjs')).href);
  return { worker, store, fake };
}

// Sends hostile reports through the real collector route, as the site would.
async function fill(worker, store, env) {
  const now = Date.now();
  const events = [];
  HOSTILE.forEach((msg, i) => {
    events.push({ kind: 'error', name: 'js_error', message: msg, props: { where: `index.html${i}` } });
    events.push({ kind: 'log', name: 'speech_error', level: 'warn', message: msg, props: { code: 'other' } });
  });
  events.push({ kind: 'timing', name: 'sign_file_download', value: 812.4 });
  events.push({ kind: 'event', name: 'sentence_signed', props: { words: 2, signs: 3 } });
  const body = JSON.stringify({ v: 1, trace: 'abcdefabcdefabcd', events });
  const req = new Request('https://collector.test/collect', {
    method: 'POST', headers: { origin: ORIGIN, 'content-type': 'text/plain;charset=UTF-8' }, body,
  });
  const res = await worker.handle(req, env, store, now);
  if (res.status !== 204) throw new Error(`collect answered ${res.status}`);
}

// Serves the real Worker's responses (headers included) for every path, on a local port.
function serveWorker(worker, store, env) {
  const server = http.createServer(async (nreq, nres) => {
    const chunks = [];
    for await (const c of nreq) chunks.push(c);
    const url = `http://127.0.0.1${nreq.url}`;
    const headers = new Headers();
    for (const [k, v] of Object.entries(nreq.headers)) {
      if (typeof v === 'string') headers.set(k, v);
    }
    const body = chunks.length ? Buffer.concat(chunks) : undefined;
    const req = new Request(url, { method: nreq.method, headers, body });
    const res = await worker.handle(req, env, store, Date.now());
    const outHeaders = {};
    res.headers.forEach((v, k) => { outHeaders[k] = v; });
    nres.writeHead(res.status, outHeaders);
    nres.end(Buffer.from(await res.arrayBuffer()));
  });
  return new Promise(resolve => server.listen(0, '127.0.0.1', () => resolve(server)));
}

async function main() {
  let mods;
  let db;
  try {
    mods = await load();
    db = await mods.fake.openDatabase();
  } catch (err) {
    console.log(`SETUP FAILED: ${err.message}`);
    process.exitCode = 2;
    return;
  }
  const store = new mods.store.D1Store(db);
  const env = { ALLOWED_ORIGIN: ORIGIN, DASHBOARD_TOKEN: TOKEN, RATE_PER_MINUTE: '600' };
  await fill(mods.worker, store, env);
  const server = await serveWorker(mods.worker, store, env);
  const base = `http://127.0.0.1:${server.address().port}`;

  const results = [];
  const check = (name, ok, detail = '') => results.push({ name, ok, detail });

  let browser;
  try {
    browser = await launchBrowser(findBrowser('chrome'));
  } catch (err) {
    console.log(`SETUP FAILED (browser): ${err.message}`);
    server.close();
    db.close();
    process.exitCode = 2;
    return;
  }

  try {
    const page = await newPage(browser.cdp, {});
    await page.send('Page.addScriptToEvaluateOnNewDocument', { source: `window.__csp = [];
      document.addEventListener('securitypolicyviolation', e => window.__csp.push(e.violatedDirective + ' ' + e.blockedURI));` });

    // 1. The page and script come with the strict headers.
    const head = await fetch(base + '/dashboard');
    const csp = head.headers.get('content-security-policy') || '';
    check('dashboard sends a Content-Security-Policy with script-src self', /script-src 'self'/.test(csp), csp);
    check('dashboard is not framable', head.headers.get('x-frame-options') === 'DENY');

    // 2. A wrong token is refused and nothing is shown.
    await page.navigate(base + '/dashboard');
    await page.waitFor("!!document.getElementById('token')", { label: 'the token box' });
    await page.typeInto('#token', WRONG);
    await page.click('#auth button');
    await page.waitFor("document.getElementById('status').textContent.indexOf('not accepted') >= 0", { label: 'the refusal', timeout: 30000 });
    const hiddenAfterWrong = await page.evaluate("document.getElementById('app').hidden === true");
    check('a wrong token shows the refusal and no data', hiddenAfterWrong);

    // 3. The right token opens the data.
    await page.typeInto('#token', TOKEN);
    await page.click('#auth button');
    await page.waitFor("!document.getElementById('app').hidden && document.querySelectorAll('#errors tr').length > 1", { label: 'the errors table', timeout: 30000 });

    // 4. Hostile text is shown as text: it is in the cells, and no element was created from it.
    const markup = await page.evaluate(`[
      document.querySelectorAll('#errors img, #errors script, #errors svg, #errors iframe, #logs img, #logs script, #logs svg, #logs iframe').length,
      document.getElementById('errors').textContent.indexOf('<img src=x onerror=window.__xss=1>') >= 0,
      document.getElementById('logs').textContent.indexOf('<svg onload=window.__xss=2>') >= 0,
      document.getElementById('logs').textContent.indexOf('"><script>') >= 0 || document.getElementById('logs').textContent.indexOf('[text]><script>') >= 0
    ].join(',')`);
    const [made, errShown, logShown, logScriptShown] = markup.split(',').map(s => s === 'true' || Number(s));
    check('no element is made from stored text (img, script, svg, iframe)', made === 0, `elements: ${made}`);
    check('hostile error text is shown as plain text', !!errShown);
    check('hostile log text is shown as plain text', !!logShown && !!logScriptShown);

    const ranScript = await page.evaluate("typeof window.__xss !== 'undefined'");
    check('no hostile script ran', ranScript === false);

    // 5. The page's own policy reports nothing, and no page errors were logged.
    const violations = await page.evaluate('window.__csp.join(" | ")');
    check('no Content-Security-Policy violations', violations === '', violations);
    // The one expected error is Chrome logging the 401 from the wrong-token attempt in step 2.
    const expected401 = page.errors.filter(e => /status of 401/.test(e)).length;
    const errors = page.errors.filter(e => !/GL Driver Message|GPU stall|favicon|status of 401/.test(e));
    check('no console errors other than the wrong-token 401', errors.length === 0 && expected401 === 1,
      `${errors.join(' | ')} | 401s: ${expected401}`);

    // 6. The token stays out of the URL, storage and page text.
    const url = await page.evaluate('location.href');
    check('the token is not in the URL', url.indexOf(TOKEN) < 0);
    const storage = await page.evaluate('[localStorage.length, sessionStorage.length, document.cookie.length].join(",")');
    check('nothing is stored in local or session storage or cookies', storage === '0,0,0', storage);
    const html = await page.evaluate('document.documentElement.outerHTML');
    check('the token is not in the page', html.indexOf(TOKEN) < 0);

    // 7. The counts and timings are there.
    const counts = await page.evaluate("document.getElementById('counts').textContent");
    check('the counts table shows the events', counts.indexOf('sentence_signed') >= 0);
    const timings = await page.evaluate("document.getElementById('timings').textContent");
    check('the timings table shows the timing', timings.indexOf('sign_file_download') >= 0);

    await page.close();
  } catch (err) {
    results.push({ name: 'the dashboard check ran to the end', ok: false, detail: err.message });
  } finally {
    await browser.close();
    server.close();
    db.close();
  }

  let failed = 0;
  for (const r of results) {
    if (!r.ok) failed += 1;
    console.log(`${r.ok ? 'PASS' : 'FAIL'}  ${r.name}${!r.ok && r.detail ? `  (${r.detail})` : ''}`);
  }
  console.log(`${results.length - failed} of ${results.length} dashboard checks passed`);
  process.exitCode = failed ? 1 : 0;
  await sleep(10);
}

main().catch(err => {
  console.log(`SETUP FAILED: ${err.message}`);
  process.exitCode = 2;
});
