'use strict';
// Minimal Chrome DevTools Protocol client for the end-to-end checks.
// The browser is started with --remote-debugging-pipe, so messages travel over
// extra stdio pipes (JSON, each message ends with a NUL byte). That needs no
// WebSocket package, so only Node built-ins are used and Node 20 works.

const { spawn } = require('child_process');
const EventEmitter = require('events');
const fs = require('fs');
const os = require('os');
const path = require('path');

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

class Cdp extends EventEmitter {
  constructor(child) {
    super();
    this.child = child;
    this.nextId = 1;
    this.setMaxListeners(0); // one listener per page opened in the run; the checks open many pages
    this.pending = new Map();
    this.buf = Buffer.alloc(0);
    this.closed = false;
    child.stdio[4].on('data', chunk => this._onData(chunk));
    child.stdio[4].on('error', () => {});
    child.stdio[3].on('error', () => {});
  }

  _onData(chunk) {
    this.buf = Buffer.concat([this.buf, chunk]);
    let end;
    while ((end = this.buf.indexOf(0)) !== -1) {
      const text = this.buf.subarray(0, end).toString('utf8');
      this.buf = this.buf.subarray(end + 1);
      if (text) this._dispatch(JSON.parse(text));
    }
  }

  _dispatch(msg) {
    if (msg.id !== undefined) {
      const p = this.pending.get(msg.id);
      if (!p) return;
      this.pending.delete(msg.id);
      if (msg.error) p.reject(new Error(`${p.method}: ${msg.error.message}`));
      else p.resolve(msg.result || {});
      return;
    }
    this.emit('event', msg.sessionId || '', msg.method, msg.params || {});
  }

  send(method, params = {}, sessionId) {
    if (this.closed) return Promise.reject(new Error(`${method}: browser is closed${this.exitInfo ? " (" + this.exitInfo + ")" : ""}`));
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, method });
      this.child.stdio[3].write(JSON.stringify({ id, method, params, sessionId }) + '\0');
    });
  }

  failAll(reason) {
    this.closed = true;
    for (const [id, p] of this.pending) {
      this.pending.delete(id);
      p.reject(new Error(`${p.method}: ${reason}`));
    }
  }
}

// Flags that make WebGL work without a GPU (SwiftShader), on Windows, macOS and Linux runners.
function browserArgs(userDir) {
  const args = [
    '--headless=new',
    '--remote-debugging-pipe',
    `--user-data-dir=${userDir}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-extensions',
    '--disable-background-networking',
    '--use-angle=swiftshader',
    '--enable-unsafe-swiftshader',
    '--ignore-gpu-blocklist',
    '--enable-webgl',
    'about:blank',
  ];
  if (process.platform === 'linux') args.push('--no-sandbox', '--disable-dev-shm-usage');
  return args;
}

async function launchBrowser(exe) {
  const userDir = fs.mkdtempSync(path.join(os.tmpdir(), 'signify-e2e-'));
  const child = spawn(exe, browserArgs(userDir), {
    stdio: ['ignore', 'ignore', 'pipe', 'pipe', 'pipe'],
    windowsHide: true,
  });
  let stderrTail = '';
  child.stderr.on('data', chunk => { stderrTail = (stderrTail + chunk).slice(-4000); });
  const cdp = new Cdp(child);
  const exited = new Promise(resolve => child.once('exit', code => {
    cdp.exitInfo = `exit code ${code}, stderr: ${stderrTail.slice(-600)}`;
    cdp.failAll(`browser exited with code ${code}. stderr: ${stderrTail.slice(-600)}`);
    resolve();
  }));

  async function close() {
    if (child.exitCode === null && child.signalCode === null) {
      cdp.send('Browser.close').catch(() => {});
      await Promise.race([exited, sleep(5000)]);
    }
    if (child.exitCode === null && child.signalCode === null) child.kill();
    await Promise.race([exited, sleep(5000)]);
    // Chrome can keep a file lock for a moment after exit on Windows, so retry and then give up quietly.
    for (let i = 0; i < 5; i++) {
      try { fs.rmSync(userDir, { recursive: true, force: true }); return; } catch (_) { await sleep(300); }
    }
  }

  return { cdp, close };
}

class Page {
  constructor(cdp, sessionId, browserContextId) {
    this.cdp = cdp;
    this.sessionId = sessionId;
    this.browserContextId = browserContextId;
    this.errors = [];
    this.warnings = [];
    this.onPaused = null;
    this.closed = false;
    // Kept so close() can remove it: a listener left behind would still be called for every event of the run.
    this._listener = (sid, method, params) => {
      if (sid === this.sessionId) this._onEvent(method, params);
    };
    cdp.on('event', this._listener);
  }

  _onEvent(method, params) {
    if (method === 'Runtime.consoleAPICalled') {
      const text = (params.args || []).map(a => a.value !== undefined ? String(a.value) : (a.description || a.type)).join(' ');
      if (params.type === 'error' || params.type === 'assert') this.errors.push(text);
      else if (params.type === 'warning') this.warnings.push(text);
    } else if (method === 'Runtime.exceptionThrown') {
      const d = params.exceptionDetails || {};
      this.errors.push(`exception: ${(d.exception && d.exception.description) || d.text || 'unknown'}`);
    } else if (method === 'Log.entryAdded') {
      const e = params.entry || {};
      const text = `${e.text || ''}${e.url ? ' ' + e.url : ''}`;
      if (e.level === 'error') this.errors.push(text);
      else if (e.level === 'warning') this.warnings.push(text);
    } else if (method === 'Fetch.requestPaused' && this.onPaused) {
      this.onPaused(params).catch(err => this.errors.push(`request handler: ${err.message}`));
    }
  }

  send(method, params = {}) {
    return this.cdp.send(method, params, this.sessionId);
  }

  async evaluate(expression) {
    const r = await this.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) {
      const d = r.exceptionDetails;
      throw new Error((d.exception && d.exception.description) || d.text || 'evaluate failed');
    }
    return r.result.value;
  }

  // Polls a page expression until it is truthy. Polls every 100 ms; there are no fixed sleeps.
  async waitFor(expression, { timeout = 60000, label = expression } = {}) {
    const deadline = Date.now() + timeout;
    let last;
    for (;;) {
      try {
        last = await this.evaluate(expression);
        if (last) return last;
      } catch (err) {
        last = `error: ${err.message}`;
      }
      if (Date.now() > deadline) {
        throw new Error(`timed out after ${timeout} ms waiting for ${label}; last value: ${JSON.stringify(last)}`);
      }
      await sleep(100);
    }
  }

  async navigate(url) {
    await this.send('Page.navigate', { url });
  }

  // Clicks the centre of an element the way a user would: real mouse events at its position.
  async click(selector) {
    await this.evaluate(`document.querySelector(${JSON.stringify(selector)}).scrollIntoView({block:'center'})`);
    const p = await this.evaluate(`(() => {
      const r = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect();
      return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
    })()`);
    await this.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: p.x, y: p.y });
    await this.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: p.x, y: p.y, button: 'left', clickCount: 1 });
    await this.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: p.x, y: p.y, button: 'left', clickCount: 1 });
  }

  async pressEnter() {
    const key = { key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, nativeVirtualKeyCode: 13 };
    await this.send('Input.dispatchKeyEvent', { type: 'keyDown', text: '\r', unmodifiedText: '\r', ...key });
    await this.send('Input.dispatchKeyEvent', { type: 'keyUp', ...key });
  }

  // Focuses the field, selects what is in it, and types the text, so the text replaces the old value.
  async typeInto(selector, text) {
    await this.evaluate(`(() => { const el = document.querySelector(${JSON.stringify(selector)});
      el.scrollIntoView({block:'center'}); el.focus(); el.select(); return true; })()`);
    if (text) await this.send('Input.insertText', { text });
    else await this.evaluate(`document.querySelector(${JSON.stringify(selector)}).value = ''`);
  }

  // full: true captures the whole page, not only the visible part.
  async screenshot(file, { full = false } = {}) {
    const params = { format: 'png' };
    if (full) {
      const m = await this.send('Page.getLayoutMetrics');
      const size = m.cssContentSize || m.contentSize;
      params.captureBeyondViewport = true;
      params.clip = { x: 0, y: 0, width: Math.ceil(size.width), height: Math.ceil(size.height), scale: 1 };
    }
    const { data } = await this.send('Page.captureScreenshot', params);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, Buffer.from(data, 'base64'));
  }

  // Closes the page and its browser context. A page left open keeps running its render loop (three.js draws
  // every frame), so it slows every check that runs after it. Safe to call more than once.
  async close() {
    if (this.closed) return;
    this.closed = true;
    this.cdp.off('event', this._listener);
    await this.cdp.send('Target.disposeBrowserContext', { browserContextId: this.browserContextId }).catch(() => {});
  }
}

// Creates an isolated browser context (its own storage) and a page in it, with optional device emulation.
async function newPage(cdp, { viewport = null, touch = false } = {}) {
  const { browserContextId } = await cdp.send('Target.createBrowserContext');
  const { targetId } = await cdp.send('Target.createTarget', { url: 'about:blank', browserContextId });
  const { sessionId } = await cdp.send('Target.attachToTarget', { targetId, flatten: true });
  const page = new Page(cdp, sessionId, browserContextId);
  await page.send('Page.enable');
  await page.send('Runtime.enable');
  await page.send('Log.enable');
  if (viewport) {
    await page.send('Emulation.setDeviceMetricsOverride', {
      width: viewport.width,
      height: viewport.height,
      deviceScaleFactor: viewport.dpr || 1,
      mobile: !!viewport.mobile,
    });
  }
  if (touch) await page.send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 });
  return page;
}

module.exports = { launchBrowser, newPage, sleep };
