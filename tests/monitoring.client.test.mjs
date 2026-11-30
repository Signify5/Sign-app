// Tests for the reports client in the site (gloss_to_asl/assets/hand/telemetry.js). It runs in a VM with a fake
// window, navigator, timers and fetch. Node built-ins only. Run: node --test tests/monitoring.client.test.mjs

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { readFileSync } from 'node:fs';
import { webcrypto } from 'node:crypto';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SOURCE = readFileSync(path.join(HERE, '..', 'gloss_to_asl', 'assets', 'hand', 'telemetry.js'), 'utf8');
const URL_BASE = 'https://signify-telemetry.example.workers.dev';

// Loads the client with fake browser objects. Returns the API, the sent requests, and helpers to run timers.
function load({ nav = {}, base = URL_BASE, fetchImpl, winExtra = {} } = {}) {
  const sent = [];
  const listeners = {};
  const timers = [];
  const win = {
    SIGNIFY_TELEMETRY: base === null ? undefined : { url: base },
    navigator: nav,
    crypto: webcrypto,
    addEventListener(type, fn) { (listeners[type] = listeners[type] || []).push(fn); },
    ...winExtra,
  };
  const sandbox = {
    window: win,
    fetch: fetchImpl || ((url, init) => { sent.push({ url, init, body: JSON.parse(init.body) }); return Promise.resolve({ ok: true }); }),
    setTimeout: (fn) => { timers.push(fn); return timers.length; },
    clearTimeout() {},
    console,
  };
  vm.createContext(sandbox);
  vm.runInContext(SOURCE, sandbox, { filename: 'telemetry.js' });
  const fire = (type, ev = {}) => (listeners[type] || []).forEach(fn => fn(ev));
  const runTimers = () => { while (timers.length) timers.shift()(); };
  return { api: win.signifyTelemetry, sent, fire, runTimers, win };
}

const events = sent => sent.flatMap(s => s.body.events);

describe('nothing is sent before the age check passes', () => {
  test('events and errors queue up but no request is made until allow()', () => {
    const c = load();
    c.api.event('mic_start');
    c.api.timing('time_to_ready', 900);
    c.api.error('js_error', 'boom');
    c.runTimers();
    assert.equal(c.sent.length, 0);
  });

  test('allow() sends the page view and what was queued, with one trace id', () => {
    const c = load();
    c.api.timing('time_to_ready', 900);
    c.api.allow();
    c.runTimers();
    const names = events(c.sent).map(e => e.name);
    assert.deepEqual(names, ['page_view', 'time_to_ready']);
    assert.match(c.sent[0].body.trace, /^[0-9a-f]{16}$/);
    assert.equal(new Set(c.sent.map(s => s.body.trace)).size, 1);
  });

  test('before allow(), at most 50 reports wait in memory', () => {
    const c = load();
    for (let i = 0; i < 80; i++) c.api.event('mic_start');
    c.api.allow();
    c.runTimers();
    assert.ok(events(c.sent).length <= 51);
  });
});

describe('requests are sent the way the collector expects', () => {
  test('a POST to /collect with a text/plain body and no credentials', () => {
    const c = load();
    c.api.allow();
    c.runTimers();
    const req = c.sent[0];
    assert.equal(req.url, URL_BASE + '/collect');
    assert.equal(req.init.method, 'POST');
    assert.equal(req.init.mode, 'no-cors');
    assert.equal(req.init.credentials, 'omit');
    assert.equal(req.init.headers['content-type'], 'text/plain;charset=UTF-8');
    assert.equal(req.body.v, 1);
  });

  test('a trailing slash in the configured address is removed', () => {
    const c = load({ base: URL_BASE + '///' });
    c.api.allow();
    c.runTimers();
    assert.equal(c.sent[0].url, URL_BASE + '/collect');
  });

  test('batches hold at most 20 events', () => {
    const c = load();
    c.api.allow();
    for (let i = 0; i < 45; i++) c.api.event('mic_start');
    c.runTimers();
    for (const s of c.sent) assert.ok(s.body.events.length <= 20);
    assert.equal(events(c.sent).length, 46);
  });

  test('no collector address means nothing is ever sent', () => {
    const c = load({ base: null });
    c.api.allow();
    c.api.event('mic_start');
    c.runTimers();
    assert.equal(c.sent.length, 0);
  });

  test('a failed or throwing send is dropped quietly and does not stop the page', () => {
    const rejecting = load({ fetchImpl: () => Promise.reject(new Error('blocked')) });
    rejecting.api.allow();
    rejecting.runTimers();
    const throwing = load({ fetchImpl: () => { throw new Error('no fetch'); } });
    throwing.api.allow();
    assert.doesNotThrow(() => throwing.runTimers());
  });

  test('leaving the page sends what is still queued, with keepalive', () => {
    const c = load();
    c.api.allow();
    c.api.event('speed_change', { speed: 1.5 });
    c.fire('pagehide');
    const last = c.sent[c.sent.length - 1];
    assert.equal(last.init.keepalive, true);
    assert.equal(events(c.sent).at(-1).name, 'speed_change');
  });
});

describe('Do Not Track and Global Privacy Control turn everything off', () => {
  test('navigator.doNotTrack = 1: nothing is kept or sent, even after the age check', () => {
    const c = load({ nav: { doNotTrack: '1' } });
    c.api.event('mic_start');
    c.api.allow();
    c.api.timing('time_to_ready', 10);
    c.runTimers();
    assert.equal(c.sent.length, 0);
  });

  test('window.doNotTrack = 1 is respected too', () => {
    const c = load({ winExtra: { doNotTrack: '1' } });
    c.api.allow();
    c.runTimers();
    assert.equal(c.sent.length, 0);
  });

  test('Global Privacy Control = true: nothing is sent', () => {
    const c = load({ nav: { globalPrivacyControl: true } });
    c.api.allow();
    c.api.log('warn', 'speech_error', { code: 'network' });
    c.runTimers();
    assert.equal(c.sent.length, 0);
  });

  test('a DNT of 0 or unset does not block reports', () => {
    const c = load({ nav: { doNotTrack: '0' } });
    c.api.allow();
    c.runTimers();
    assert.equal(c.sent.length, 1);
  });
});

describe('only allowed names and safe values leave the page', () => {
  test('names that are not on the list are dropped at the client', () => {
    const c = load();
    c.api.allow();
    c.api.event('sentence_text', { words: 2 });
    c.api.timing('sentence', 5);
    c.api.error('custom_error', 'x');
    c.api.log('debug', 'player_ready');
    c.runTimers();
    assert.deepEqual(events(c.sent).map(e => e.name), ['page_view']);
  });

  test('timings outside 0 to 600000 ms, NaN and strings are dropped', () => {
    const c = load();
    c.api.allow();
    for (const v of [-1, NaN, Infinity, 600001, '12']) c.api.timing('time_to_ready', v);
    c.api.timing('time_to_ready', 12.345);
    c.runTimers();
    const timings = events(c.sent).filter(e => e.kind === 'timing');
    assert.deepEqual(timings.map(t => t.value), [12.3]);
  });

  test('property values with spaces (typed text) are dropped; short words and numbers stay', () => {
    const c = load();
    c.api.allow();
    c.api.event('sentence_signed', { words: 3, signs: 2, text: 'I want pineapple', style: 'toon', speed: 1.55 });
    c.runTimers();
    const e = events(c.sent).find(x => x.name === 'sentence_signed');
    assert.deepEqual(e.props, { words: 3, signs: 2, style: 'toon', speed: 1.6 });
    assert.ok(!JSON.stringify(c.sent).includes('pineapple'));
  });

  test('error messages lose web addresses and quoted text', () => {
    const c = load();
    c.api.allow();
    c.api.error('js_error', 'Failed to fetch https://x.example/a "pineapple quartz" line', { where: 'index.html', line: 3 });
    c.runTimers();
    const e = events(c.sent).find(x => x.kind === 'error');
    assert.equal(e.message, 'Failed to fetch [link] [text] line');
    assert.ok(!JSON.stringify(c.sent).includes('quartz'));
  });

  test('a speech error code outside the known list is sent as other', () => {
    const c = load();
    c.api.allow();
    c.api.log('warn', 'speech_error', { code: 'my secret words' });
    c.runTimers();
    assert.equal(events(c.sent).find(x => x.kind === 'log').props, undefined, 'a value with spaces is dropped');
  });

  test('the client sends a random trace per page load, not a stored id', () => {
    const a = load();
    const b = load();
    a.api.allow();
    b.api.allow();
    a.runTimers();
    b.runTimers();
    assert.notEqual(a.sent[0].body.trace, b.sent[0].body.trace);
  });
});

describe('the client never persists anything and never writes into the page', () => {
  test('no storage, cookies, IndexedDB or innerHTML in telemetry.js', () => {
    for (const bad of ['localStorage', 'sessionStorage', 'document.cookie', 'indexedDB', 'innerHTML', 'eval(', 'Function(']) {
      assert.ok(!SOURCE.includes(bad), bad);
    }
  });

  test('telemetry.js is ASCII and cannot end a script tag', () => {
    assert.ok(/^[\x00-\x7f]*$/.test(SOURCE), 'ASCII only');
    assert.ok(!SOURCE.toLowerCase().includes('</script'));
  });

  test('uncaught errors and unhandled rejections are reported once the age check has passed', () => {
    const c = load();
    c.fire('error', { message: 'Cannot read properties of undefined', filename: 'https://x.example/app/index.html?v=2', lineno: 9, colno: 4 });
    c.fire('unhandledrejection', { reason: new Error('gone "wrong"') });
    c.api.allow();
    c.runTimers();
    const errs = events(c.sent).filter(e => e.kind === 'error');
    assert.equal(errs.length, 2);
    assert.equal(errs[0].props.where, 'index.html');
    assert.equal(errs[0].props.line, 9);
    assert.equal(errs[1].name, 'js_rejection');
    assert.equal(errs[1].message, 'gone [text]');
  });
});

describe('the names in the client match the collector', () => {
  test('the client and monitoring/src/core.mjs list the same names', async () => {
    const core = await import('../monitoring/src/core.mjs');
    for (const kind of ['event', 'timing', 'error', 'log']) {
      const m = new RegExp(`${kind}: \\[([^\\]]*)\\]`).exec(SOURCE);
      assert.ok(m, kind);
      const names = [...m[1].matchAll(/'([a-z_]+)'/g)].map(x => x[1]);
      assert.deepEqual(names, core.NAMES[kind], kind);
    }
  });
});
