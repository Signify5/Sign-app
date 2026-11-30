'use strict';
// End-to-end checks for the usage and error reports, in headless Chrome. A local fake collector stands in for the
// Cloudflare Worker. Two copies of the site are built: one with TELEMETRY_URL set to the fake collector, and one
// with it empty. Node built-ins only. run.js calls runTelemetrySuite after the main checks.

const fs = require('fs');
const http = require('http');
const path = require('path');
const { newPage, sleep } = require('./cdp');
const { buildSite, serve } = require('./site');
const { passAgeGate } = require('./checks');

const SENTENCE = 'my pineapple quartz';   // typed text: must never leave the browser
const SECRET_WORDS = ['pineapple', 'quartz'];
const READY_TIMEOUT = 120000;
const FLUSH_WAIT = 2600;                   // the client sends queued reports at most 2 s after they are made
const TEXT_TYPE = 'text/plain;charset=UTF-8';
// Runs before any page script. Counts sentences the site signed (not the "unsigned" placeholders).
const COUNTER = `window.__tel = { signed: 0 };
document.addEventListener('signed', e => { if (!(e.detail && e.detail.unsigned)) window.__tel.signed += 1; });`;

// A stand-in collector. It keeps every request body and answers 204, as the Worker does for a valid batch.
function startCollector() {
  const requests = [];
  const server = http.createServer((req, res) => {
    let body = '';
    req.setEncoding('utf8');
    req.on('data', chunk => { body += chunk; if (body.length > 65536) req.destroy(); });
    req.on('end', () => {
      requests.push({ method: req.method, url: req.url, contentType: req.headers['content-type'] || '', body });
      res.writeHead(204, { 'access-control-allow-origin': '*' });
      res.end();
    });
  });
  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      resolve({
        url: `http://127.0.0.1:${server.address().port}`,
        requests,
        close: () => new Promise(done => {
          if (server.listening) {
            server.closeAllConnections && server.closeAllConnections();
            server.close(() => done());
          } else done();
        }),
      });
    });
  });
}

async function pollUntil(fn, timeout, label) {
  const deadline = Date.now() + timeout;
  for (;;) {
    if (fn()) return;
    if (Date.now() > deadline) throw new Error(`timed out after ${timeout} ms waiting for ${label}`);
    await sleep(100);
  }
}

// Every event in the requests so far, with its trace id and content type. Throws if a body has the wrong shape.
function parsedEvents(requests) {
  const out = [];
  for (const r of requests) {
    const body = JSON.parse(r.body);
    if (body.v !== 1 || !/^[0-9a-f]{16}$/.test(body.trace) || !Array.isArray(body.events)) {
      throw new Error(`unexpected report shape: ${r.body.slice(0, 160)}`);
    }
    for (const e of body.events) out.push({ ...e, trace: body.trace, contentType: r.contentType });
  }
  return out;
}

// Records the URLs the page requests (CDP Network domain). Call enable() before navigating.
function watchRequests(page) {
  const urls = [];
  page.cdp.on('event', (sid, method, params) => {
    if (sid === page.sessionId && method === 'Network.requestWillBeSent') urls.push(params.request.url);
  });
  return { urls, enable: () => page.send('Network.enable') };
}

async function openApp(newTracked, base, extraScript) {
  const app = await newTracked();
  await app.send('Page.addScriptToEvaluateOnNewDocument', { source: COUNTER });
  if (extraScript) await app.send('Page.addScriptToEvaluateOnNewDocument', { source: extraScript });
  await app.navigate(base);
  return app;
}

async function typeSentence(app, text) {
  await app.waitFor("document.getElementById('app').dataset.state === 'ready'", { timeout: READY_TIMEOUT, label: 'ready' });
  await app.typeInto('#text', text);
  await app.pressEnter();
  await app.waitFor('window.__tel.signed >= 1', { timeout: 60000, label: 'the sentence to be signed' });
}

// True when a console or network error line names the collector's address.
function mentionsCollector(line, url) {
  return typeof line === 'string' && line.includes(url.replace(/^https?:\/\//, ''));
}

async function runTelemetrySuite({ cdp, onResult }) {
  const results = [];
  const collector = await startCollector();
  const pages = [];
  const newTracked = async () => {
    const p = await newPage(cdp, {});
    pages.push(p);
    return p;
  };
  // Pages a check opens are closed when it ends, so a page never keeps rendering into the checks after it.
  // The shared app page (see below) is kept until the check that is its last user has finished.
  let app = null;
  const record = async (name, fn) => {
    const start = Date.now();
    const before = new Set(pages);
    let result;
    try {
      const detail = await fn();
      result = { name, ok: true, ms: Date.now() - start, detail: detail || '' };
    } catch (err) {
      result = { name, ok: false, ms: Date.now() - start, detail: err.message };
    }
    for (const p of [...pages]) {
      if (!before.has(p) && p !== app) await p.close();
    }
    results.push(result);
    if (onResult) onResult(result);
  };
  let site = null;
  let server = null;
  let plain = null;
  let plainServer = null;

  try {
    site = buildSite({ telemetryUrl: collector.url });
    server = await serve(site.web);
    const indexHtml = fs.readFileSync(path.join(site.web, 'index.html'), 'utf8');

    await record('the build with a collector puts the address and the client in the page', async () => {
      if (!indexHtml.includes(`"url":"${collector.url}"`)) throw new Error('collector address not in the page');
      if (!indexHtml.includes('window.signifyTelemetry')) throw new Error('reports client not in the page');
      return `collector ${collector.url}`;
    });

    await record('no report is sent before the age check passes', async () => {
      app = await openApp(newTracked, server.baseUrl);
      await app.waitFor("!document.getElementById('gate').hidden && !document.getElementById('ageForm').hidden",
        { label: 'the age check to be shown' });
      await app.waitFor('!!window.player', { timeout: READY_TIMEOUT, label: 'the signer to be built behind the age check' });
      await sleep(FLUSH_WAIT + 500);
      if (collector.requests.length) {
        throw new Error(`${collector.requests.length} report request(s) sent before the age check passed`);
      }
      await passAgeGate(app);
      await pollUntil(() => collector.requests.length > 0, 20000, 'the first report after the age check');
      return 'no request before the pass; reports arrived after it';
    });

    await record('reports after the pass hold no typed text and have the expected shape', async () => {
      await typeSentence(app, SENTENCE);
      await pollUntil(() => parsedEvents(collector.requests).some(e => e.name === 'sentence_signed'), 20000, 'a sentence_signed report');
      await sleep(FLUSH_WAIT);
      const events = parsedEvents(collector.requests);
      const names = new Set(events.map(e => e.name));
      for (const want of ['page_view', 'sentence_signed', 'time_to_ready']) {
        if (!names.has(want)) throw new Error(`no ${want} report (got: ${[...names].join(', ')})`);
      }
      const everything = collector.requests.map(r => r.body).join('\n').toLowerCase();
      for (const word of SECRET_WORDS) {
        if (everything.includes(word)) throw new Error(`typed text "${word}" was sent`);
      }
      if (events.some(e => e.contentType !== TEXT_TYPE)) throw new Error('a report had an unexpected content type');
      if (new Set(events.map(e => e.trace)).size !== 1) throw new Error('one page load sent more than one trace id');
      const signed = events.find(e => e.name === 'sentence_signed');
      if (!signed.props || typeof signed.props.words !== 'number') throw new Error('sentence_signed has no word count');
      return `${events.length} events: ${[...names].join(', ')}; no typed words; one trace id`;
    });

    await record('a visitor under 13 sends nothing', async () => {
      const before = collector.requests.length;
      const blocked = await openApp(newTracked, server.baseUrl);
      await blocked.waitFor("!document.getElementById('gate').hidden && !document.getElementById('ageForm').hidden",
        { label: 'the age check to be shown' });
      await blocked.typeInto('#age', '10');
      await blocked.pressEnter();
      await blocked.waitFor("!document.getElementById('gateBlock').hidden", { label: 'the block message' });
      await sleep(FLUSH_WAIT + 500);
      const sent = collector.requests.length - before;
      if (sent) throw new Error(`${sent} report request(s) for a blocked visitor`);
      return 'blocked: no report request';
    });

    if (app) {
      await app.close();
      app = null;
    }

    for (const [label, script] of [
      ['Do Not Track', "Object.defineProperty(navigator,'doNotTrack',{get:()=>'1'});"],
      ['Global Privacy Control', "Object.defineProperty(navigator,'globalPrivacyControl',{get:()=>true});"],
    ]) {
      await record(`${label} on: nothing is sent, even after a pass`, async () => {
        const before = collector.requests.length;
        const dnt = await openApp(newTracked, server.baseUrl, script);
        await passAgeGate(dnt);
        await typeSentence(dnt, SENTENCE);
        await sleep(FLUSH_WAIT + 500);
        const sent = collector.requests.length - before;
        if (sent) throw new Error(`${sent} report request(s) with ${label} on`);
        return `${label} on: the site still signs; 0 report requests`;
      });
    }

    await record('a collector that cannot be reached does not break the site', async () => {
      await collector.close();
      const down = await openApp(newTracked, server.baseUrl);
      await passAgeGate(down);
      await typeSentence(down, 'thank you');
      const words = await down.evaluate("[...document.getElementById('words').children].map(s => s.textContent).join(' ')");
      if (!words) throw new Error('no ASL words after a sentence with the collector down');
      const other = down.errors.filter(e => !mentionsCollector(e, collector.url) && !/ERR_CONNECTION_REFUSED|Failed to load resource/.test(e));
      if (other.length) throw new Error(`console errors: ${other.join(' | ')}`);
      return `signed with the collector down: ${words}`;
    });

    await record('without TELEMETRY_URL the page has no client and no request goes to /collect', async () => {
      const unused = await startCollector();
      try {
        plain = buildSite();
        plainServer = await serve(plain.web);
        const html = fs.readFileSync(path.join(plain.web, 'index.html'), 'utf8');
        // The page's own fallback line mentions window.signifyTelemetry, so look for the client's assignment instead.
        if (html.includes('SIGNIFY_TELEMETRY') || html.includes('window.signifyTelemetry = {') || html.includes('/collect')) {
          throw new Error('the reports client is in a build with no collector');
        }
        const page = await newTracked();
        await page.send('Page.addScriptToEvaluateOnNewDocument', { source: COUNTER });
        const net = watchRequests(page);
        await net.enable();
        await page.navigate(plainServer.baseUrl);
        await passAgeGate(page);
        await typeSentence(page, 'thank you');
        await sleep(FLUSH_WAIT + 500);
        const reportUrls = net.urls.filter(u => u.includes('/collect') || u.startsWith(unused.url));
        if (reportUrls.length) throw new Error(`requests to a collector: ${reportUrls.join(', ')}`);
        if (unused.requests.length) throw new Error('the unused collector received a request');
        return `no collector configured: ${net.urls.length} page requests, none to /collect`;
      } finally {
        await unused.close();
      }
    });
  } finally {
    for (const p of pages) await p.close();
    if (server) await server.close();
    if (plainServer) await plainServer.close();
    if (site) fs.rmSync(site.dir, { recursive: true, force: true });
    if (plain) fs.rmSync(plain.dir, { recursive: true, force: true });
    await collector.close();
  }
  return results;
}

module.exports = { runTelemetrySuite };
