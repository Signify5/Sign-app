// Tests for the Signify collector (monitoring/). Node built-ins only. The database tests run the real SQL in
// SQLite through tests/monitoring/fake_d1.mjs, so they need Python 3 (set PYTHON if it is not on PATH).
// Run: node --test tests/monitoring.collector.test.mjs

import { after, before, describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync, spawn } from 'node:child_process';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { readFileSync } from 'node:fs';

import * as core from '../monitoring/src/core.mjs';
import { D1Store, SQL } from '../monitoring/src/store.mjs';
import { DASHBOARD_HTML, DASHBOARD_JS } from '../monitoring/src/dashboard.mjs';
import { handle, runRetention } from '../monitoring/src/worker.mjs';
import { openDatabase } from './monitoring/fake_d1.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..');
const ORIGIN = 'https://signify5.github.io';
const TOKEN = 'test-token-0123456789abcdef';
const DAY = 86400000;
const NOW = Date.UTC(2026, 10, 29, 12, 0, 0);

const goodEvent = { kind: 'event', name: 'page_view', props: { page: 'app' } };
const timing = (name, value) => ({ kind: 'timing', name, value });
const batch = (events, trace = '0123456789abcdef') => JSON.stringify({ v: 1, trace, events });

// ---- pure logic ----

describe('scrubbing and fingerprints', () => {
  test('web addresses and quoted text are removed, control characters too', () => {
    const out = core.scrubMessage('Failed to fetch https://x.example/a?q=1 near "pineapple quartz" and \u0007 bell');
    assert.equal(out, 'Failed to fetch [link] near [text] and bell');
    assert.ok(!out.includes('pineapple'));
  });

  test('messages are capped at 160 characters', () => {
    assert.equal(core.scrubMessage('a'.repeat(500)).length, 160);
  });

  test('scrubbing is idempotent and tolerates missing input', () => {
    const once = core.scrubMessage('x "y" https://a.b/c');
    assert.equal(core.scrubMessage(once), once);
    assert.equal(core.scrubMessage(undefined), '');
  });

  test('fingerprints are stable and differ for different text', () => {
    assert.equal(core.fingerprint('js_error|index|boom'), core.fingerprint('js_error|index|boom'));
    assert.notEqual(core.fingerprint('js_error|index|boom'), core.fingerprint('js_error|index|bang'));
    assert.match(core.fingerprint('x'), /^[0-9a-f]{8}$/);
  });
});

describe('event validation', () => {
  test('accepts every allowed name for its kind', () => {
    for (const name of core.NAMES.event) assert.equal(core.validateEvent({ kind: 'event', name }).ok, true, name);
    for (const name of core.NAMES.timing) {
      assert.equal(core.validateEvent({ kind: 'timing', name, value: 12.34 }).ok, true, name);
    }
    for (const name of core.NAMES.error) assert.equal(core.validateEvent({ kind: 'error', name, message: 'm' }).ok, true, name);
    for (const name of core.NAMES.log) {
      assert.equal(core.validateEvent({ kind: 'log', name, level: 'info', message: 'm' }).ok, true, name);
    }
  });

  test('rejects unknown names, unknown kinds and names filed under the wrong kind', () => {
    assert.equal(core.validateEvent({ kind: 'event', name: 'sentence_text' }).ok, false);
    assert.equal(core.validateEvent({ kind: 'metric', name: 'page_view' }).ok, false);
    assert.equal(core.validateEvent({ kind: 'event', name: 'time_to_ready' }).ok, false);
    assert.equal(core.validateEvent(null).ok, false);
    assert.equal(core.validateEvent(['page_view']).ok, false);
  });

  test('an injection attempt in a name is rejected before any SQL is built', () => {
    const r = core.validateEvent({ kind: 'event', name: "x'); DROP TABLE events; --" });
    assert.equal(r.ok, false);
  });

  test('timings must be finite numbers between 0 and 600000 ms', () => {
    assert.equal(core.validateEvent(timing('time_to_ready', -1)).ok, false);
    assert.equal(core.validateEvent(timing('time_to_ready', NaN)).ok, false);
    assert.equal(core.validateEvent(timing('time_to_ready', Infinity)).ok, false);
    assert.equal(core.validateEvent(timing('time_to_ready', 600001)).ok, false);
    assert.equal(core.validateEvent(timing('time_to_ready', '120')).ok, false);
    const ok = core.validateEvent(timing('time_to_ready', 123.456));
    assert.equal(ok.row.value, 123.5);
  });

  test('log levels are checked', () => {
    assert.equal(core.validateEvent({ kind: 'log', name: 'player_ready', level: 'debug' }).ok, false);
  });

  test('properties: only short safe words and small numbers survive', () => {
    const r = core.validateEvent({
      kind: 'event', name: 'sentence_signed',
      props: { words: 3, signs: 2.25, style: 'toon', 'bad key': 1, Upper: 'x', text: 'I dont want', nested: { a: 1 }, big: 1e9 },
    });
    assert.deepEqual(r.row.props, { words: 3, signs: 2.3, style: 'toon' });
  });

  test('at most six properties are kept', () => {
    const props = {};
    for (let i = 0; i < 12; i++) props[`k${String.fromCharCode(97 + i)}`] = i;
    const r = core.validateEvent({ kind: 'event', name: 'speed_change', props });
    assert.equal(Object.keys(r.row.props).length, 6);
  });

  test('error messages are scrubbed and a fingerprint groups equal errors', () => {
    const a = core.validateEvent({ kind: 'error', name: 'js_error', message: 'bad "secret" at https://x.y/z', props: { where: 'index.html' } });
    const b = core.validateEvent({ kind: 'error', name: 'js_error', message: 'bad "other" at https://q.r/s', props: { where: 'index.html' } });
    assert.equal(a.row.message, 'bad [text] at [link]');
    assert.equal(a.row.fingerprint, b.row.fingerprint);
  });
});

describe('batch parsing', () => {
  test('a good batch keeps the valid events and counts the rest', () => {
    const r = core.parseBatch(batch([goodEvent, { kind: 'event', name: 'nope' }, timing('sentence_to_sign', 40)]));
    assert.equal(r.ok, true);
    assert.equal(r.rows.length, 2);
    assert.equal(r.rejected, 1);
    assert.equal(r.trace, '0123456789abcdef');
  });

  test('bad JSON, wrong version, bad trace, empty and oversized lists are refused with 400', () => {
    const cases = [
      '{not json',
      JSON.stringify({ v: 2, trace: '0123456789abcdef', events: [goodEvent] }),
      JSON.stringify({ v: 1, trace: 'XYZ', events: [goodEvent] }),
      JSON.stringify({ v: 1, trace: '0123456789abcdef', events: [] }),
      JSON.stringify({ v: 1, trace: '0123456789abcdef', events: Array(51).fill(goodEvent) }),
      JSON.stringify({ v: 1, trace: '0123456789abcdef', events: [{ kind: 'event', name: 'nope' }] }),
    ];
    for (const text of cases) {
      const r = core.parseBatch(text);
      assert.equal(r.ok, false, text.slice(0, 60));
      assert.equal(r.status, 400);
    }
  });
});

describe('percentiles and timing stats', () => {
  test('nearest-rank percentiles on 1 to 100', () => {
    const v = Array.from({ length: 100 }, (_, i) => i + 1);
    assert.equal(core.percentile(v, 50), 50);
    assert.equal(core.percentile(v, 95), 95);
    assert.equal(core.percentile(v, 99), 99);
    assert.equal(core.percentile(v, 100), 100);
  });

  test('a single value is every percentile, and no values give null', () => {
    assert.equal(core.percentile([7], 99), 7);
    assert.equal(core.percentile([], 50), null);
  });

  test('timingStats groups by name and sorts before taking percentiles', () => {
    const rows = [{ name: 'b', value: 3 }, { name: 'a', value: 30 }, { name: 'a', value: 10 }, { name: 'a', value: 20 }];
    const stats = core.timingStats(rows);
    assert.deepEqual(stats.map(s => s.name), ['a', 'b']);
    assert.deepEqual({ p50: stats[0].p50, p95: stats[0].p95, count: stats[0].count }, { p50: 20, p95: 30, count: 3 });
  });
});

describe('auth, windows, rate buckets and alert rules', () => {
  test('a token must match exactly and an unset or short secret never matches', () => {
    assert.equal(core.tokenMatches(TOKEN, TOKEN), true);
    assert.equal(core.tokenMatches(TOKEN + 'x', TOKEN), false);
    assert.equal(core.tokenMatches(TOKEN.slice(1), TOKEN), false);
    assert.equal(core.tokenMatches(null, TOKEN), false);
    assert.equal(core.tokenMatches('short', 'short'), false);
    assert.equal(core.tokenMatches(TOKEN, undefined), false);
  });

  test('bearer header parsing', () => {
    assert.equal(core.bearerToken(`Bearer ${TOKEN}`), TOKEN);
    assert.equal(core.bearerToken(`Basic ${TOKEN}`), null);
    assert.equal(core.bearerToken(null), null);
  });

  test('windows are 1d, 7d and 30d only', () => {
    assert.equal(core.windowStart(NOW, '1d'), NOW - DAY);
    assert.equal(core.windowStart(NOW, '30d'), NOW - 30 * DAY);
    assert.equal(core.windowStart(NOW, '90d'), null);
    assert.equal(core.windowStart(NOW, '__proto__'), null);
  });

  test('the alert fails on too many errors or a slow p99, and passes otherwise', () => {
    const base = { window: '1d', counts: { errors: 3 }, timings: [{ name: 'sentence_to_sign', p99: 900 }] };
    assert.equal(core.evaluateAlert(base, { maxErrors: 25, maxP99Ms: 15000 }).ok, true);
    const many = { ...base, counts: { errors: 30 } };
    assert.match(core.evaluateAlert(many, { maxErrors: 25, maxP99Ms: 15000 }).problems[0], /30 errors/);
    const slow = { ...base, timings: [{ name: 'time_to_ready', p99: 20000 }] };
    assert.match(core.evaluateAlert(slow, { maxErrors: 25, maxP99Ms: 15000 }).problems[0], /time_to_ready p99/);
    const none = { ...base, timings: [{ name: 'time_to_ready', p99: null }] };
    assert.equal(core.evaluateAlert(none, { maxErrors: 25, maxP99Ms: 15000 }).ok, true);
  });
});

describe('the client and the collector agree', () => {
  test('the names in telemetry.js are exactly the collector names', () => {
    const js = readFileSync(path.join(REPO, 'gloss_to_asl', 'assets', 'hand', 'telemetry.js'), 'utf8');
    for (const kind of ['event', 'timing', 'error', 'log']) {
      const m = new RegExp(`${kind}: \\[([^\\]]*)\\]`).exec(js);
      assert.ok(m, kind);
      const names = [...m[1].matchAll(/'([a-z_]+)'/g)].map(x => x[1]);
      assert.deepEqual(names, core.NAMES[kind], kind);
    }
  });
});

// ---- the Worker against a real SQLite database ----

describe('the collector over HTTP-shaped requests', () => {
  let db;
  let store;
  const env = { ALLOWED_ORIGIN: ORIGIN, DASHBOARD_TOKEN: TOKEN, RATE_PER_MINUTE: '600' };

  before(async () => {
    db = await openDatabase();
    store = new D1Store(db);
  });
  after(() => db && db.close());

  const post = (body, headers = {}) => new Request('https://collector.test/collect', {
    method: 'POST',
    headers: { origin: ORIGIN, 'content-type': 'text/plain;charset=UTF-8', ...headers },
    body,
  });
  const get = (path, headers = {}) => new Request('https://collector.test' + path, { headers });
  const count = async () => (await store.summaryRows(0)).countRows.reduce((n, r) => n + Number(r.n), 0);

  test('a valid batch from the site origin is stored and answered with 204', async () => {
    const before = await count();
    const res = await handle(post(batch([goodEvent, timing('time_to_ready', 800)])), env, store, NOW);
    assert.equal(res.status, 204);
    assert.equal(res.headers.get('access-control-allow-origin'), ORIGIN);
    assert.equal(await count(), before + 2);
  });

  test('another origin is refused and nothing is stored', async () => {
    const before = await count();
    const res = await handle(post(batch([goodEvent]), { origin: 'https://evil.example' }), env, store, NOW);
    assert.equal(res.status, 403);
    assert.equal(await count(), before);
  });

  test('a request with no origin is refused', async () => {
    const req = new Request('https://collector.test/collect', { method: 'POST', headers: { 'content-type': 'text/plain' }, body: batch([goodEvent]) });
    assert.equal((await handle(req, env, store, NOW)).status, 403);
  });

  test('a body in another content type is refused', async () => {
    const res = await handle(post(batch([goodEvent]), { 'content-type': 'image/png' }), env, store, NOW);
    assert.equal(res.status, 415);
  });

  test('a body over 16 KB is refused without being stored', async () => {
    const before = await count();
    const big = batch(Array(50).fill({ kind: 'log', name: 'player_ready', level: 'info', message: 'x'.repeat(2000) }));
    assert.ok(big.length > 16 * 1024);
    const res = await handle(post(big), env, store, NOW);
    assert.equal(res.status, 413);
    assert.equal(await count(), before);
  });

  test('malformed batches get 400 and nothing is stored', async () => {
    const before = await count();
    const res = await handle(post('{"v":1'), env, store, NOW);
    assert.equal(res.status, 400);
    assert.equal(await count(), before);
  });

  test('the global rate limit answers 429 once the minute is full', async () => {
    const limited = { ...env, RATE_PER_MINUTE: '2' };
    const minute = Date.UTC(2030, 0, 1, 0, 0, 0);
    const codes = [];
    for (let i = 0; i < 3; i++) codes.push((await handle(post(batch([goodEvent])), limited, store, minute + i * 1000)).status);
    assert.deepEqual(codes, [204, 204, 429]);
    const next = await handle(post(batch([goodEvent])), limited, store, minute + 61000);
    assert.equal(next.status, 204, 'a new minute has a new budget');
  });

  test('a malformed batch uses none of the minute budget', async () => {
    const tight = { ...env, RATE_PER_MINUTE: '1' };
    const minute = Date.UTC(2034, 0, 1, 0, 0, 0);
    assert.equal((await handle(post('{"v":1'), tight, store, minute)).status, 400);
    assert.equal((await handle(post('{"v":1'), tight, store, minute)).status, 400);
    assert.equal((await handle(post(batch([goodEvent])), tight, store, minute)).status, 204);
  });

  test('the daily cap refuses a batch that would go over it, and stores none of that batch', async () => {
    const capped = { ...env, DAILY_ROW_CAP: '3' };
    const day = Date.UTC(2032, 0, 5, 10, 0, 0);
    const first = await handle(post(batch([goodEvent, goodEvent])), capped, store, day);
    assert.equal(first.status, 204);
    const over = await handle(post(batch([goodEvent, goodEvent])), capped, store, day + 1000);
    assert.equal(over.status, 429);
    assert.ok(Number(over.headers.get('retry-after')) > 0);
    assert.equal(await store.rowsOn(core.dayOf(day)), 2, 'the refused batch wrote nothing');
    assert.equal((await handle(post(batch([goodEvent])), capped, store, day + 2000)).status, 204);
    assert.equal((await handle(post(batch([goodEvent])), capped, store, day + 3000)).status, 429);
    assert.equal(await store.rowsOn(core.dayOf(day)), 3);
    const nextDay = await handle(post(batch([goodEvent, goodEvent])), capped, store, day + core.DAY_MS);
    assert.equal(nextDay.status, 204, 'a new UTC day has a new cap');
  });

  test('a summary cut at the timing limit keeps the newest rows, not the first names alphabetically', async () => {
    const at = Date.UTC(2033, 0, 1, 12, 0, 0);
    const insert = (row, when) => db.prepare(SQL.insertEvent).bind(
      when, row.kind, row.name, row.value, row.level, row.message, row.fingerprint, null, 'bbbbbbbbbbbbbbbb');
    const stmts = [insert(core.validateEvent(timing('time_to_ready', 1)).row, at)];
    for (let i = 0; i < core.MAX_TIMING_ROWS; i++) {
      stmts.push(insert(core.validateEvent(timing('sign_file_download', 500)).row, at + i));
    }
    await db.batch(stmts);
    const sum = await store.summaryRows(at - core.DAY_MS);
    assert.equal(sum.timingTruncated, true);
    assert.equal(sum.timingRows.length, core.MAX_TIMING_ROWS);
    assert.ok(sum.timingRows.every(r => r.value === 500), 'the oldest row (time_to_ready) was the one left out');
    await db.prepare('DELETE FROM events WHERE trace = ?').bind('bbbbbbbbbbbbbbbb').run();
  });

  test('an SQL injection attempt in a message is stored as plain text and the table survives', async () => {
    const evil = "O'Brien ); DROP TABLE events; --";
    const res = await handle(post(batch([{ kind: 'log', name: 'speech_error', level: 'warn', message: evil, props: { code: 'other' } }])), env, store, NOW + 5000);
    assert.equal(res.status, 204);
    const sum = await store.summaryRows(NOW);
    assert.ok(sum.logRows.some(r => r.message === core.scrubMessage(evil)), 'the message is stored as given');
    assert.equal((await store.summaryRows(0)).countRows.length > 0, true, 'the events table still works');
  });

  test('the summary needs the token in the Authorization header, not in the URL', async () => {
    assert.equal((await handle(get('/api/summary'), env, store, NOW)).status, 401);
    assert.equal((await handle(get('/api/summary', { authorization: 'Bearer wrong-token-0000000000' }), env, store, NOW)).status, 401);
    const inUrl = await handle(get(`/api/summary?token=${TOKEN}`), env, store, NOW);
    assert.equal(inUrl.status, 401, 'a token in the query string is not accepted');
    assert.equal((await handle(get('/api/summary?window=1d', { authorization: `Bearer ${TOKEN}` }), env, store, NOW)).status, 200);
  });

  test('with no dashboard token configured, the summary is unavailable and nothing is shown', async () => {
    const res = await handle(get('/api/summary', { authorization: `Bearer ${TOKEN}` }), { ...env, DASHBOARD_TOKEN: undefined }, store, NOW);
    assert.equal(res.status, 503);
  });

  test('a bad window is refused', async () => {
    const res = await handle(get('/api/summary?window=90d', { authorization: `Bearer ${TOKEN}` }), env, store, NOW);
    assert.equal(res.status, 400);
  });

  test('the summary groups errors, counts events and reports percentiles', async () => {
    const t0 = NOW + 10000;
    const errs = [1, 2].map(() => ({ kind: 'error', name: 'js_error', message: 'boom at https://x.y', props: { where: 'index.html', line: 4 } }));
    const times = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000].map(v => timing('sign_file_download', v));
    await handle(post(batch([...errs, ...times, { kind: 'event', name: 'sentence_signed', props: { words: 3, signs: 2 } }], 'aaaaaaaaaaaaaaaa')), env, store, t0);
    const res = await handle(get('/api/summary?window=1d', { authorization: `Bearer ${TOKEN}` }), env, store, t0 + 1000);
    const s = await res.json();
    const group = s.errors.find(e => e.name === 'js_error');
    assert.ok(group, 'an error group exists');
    assert.equal(group.count, 2);
    assert.equal(group.message, 'boom at [link]');
    const dl = s.timings.find(t => t.name === 'sign_file_download');
    assert.equal(dl.count, 10);
    assert.equal(dl.p50, 500);
    assert.equal(dl.p95, 1000);
    assert.equal(dl.p99, 1000);
    assert.ok(s.counts.sentence_signed >= 1);
    assert.equal(s.counts.errors >= 2, true);
    assert.equal(s.timings_truncated, false);
  });

  test('retention deletes events and rate buckets older than 30 days and keeps the rest', async () => {
    const tag = 'cafecafecafecafe';
    const old = NOW - 31 * DAY;
    const young = NOW - DAY;
    await store.insertEvents([core.validateEvent(goodEvent).row], old, tag);
    await store.insertEvents([core.validateEvent(goodEvent).row], young, tag);
    await store.allowMinute(core.rateWindow(old), 1000);
    await store.allowMinute(core.rateWindow(young), 1000);
    const removed = await runRetention(store, NOW);
    assert.ok(removed >= 1);
    const left = await db.prepare('SELECT COUNT(*) AS n FROM events WHERE received_at < ?').bind(NOW - 30 * DAY).first();
    assert.equal(Number(left.n), 0);
    const kept = await db.prepare('SELECT COUNT(*) AS n FROM events WHERE received_at >= ? AND trace = ?').bind(young, tag).first();
    assert.equal(Number(kept.n), 1);
    const windows = await db.prepare('SELECT COUNT(*) AS n FROM rate_windows WHERE win < ?').bind(NOW - 30 * DAY).first();
    assert.equal(Number(windows.n), 0);
    const days = await db.prepare('SELECT COUNT(*) AS n FROM daily_rows WHERE day < ?').bind(core.dayOf(NOW - 30 * DAY)).first();
    assert.equal(Number(days.n), 0, 'old daily counts are removed');
    assert.ok(Number((await db.prepare('SELECT n FROM daily_rows WHERE day = ?').bind(core.dayOf(young)).first()).n) >= 1);
  });

  test('the dashboard page and script are served with a strict policy and no data in them', async () => {
    const page = await handle(get('/dashboard'), env, store, NOW);
    assert.equal(page.status, 200);
    assert.match(page.headers.get('content-security-policy'), /script-src 'self'/);
    assert.equal(page.headers.get('x-frame-options'), 'DENY');
    const html = await page.text();
    assert.ok(!html.includes(TOKEN), 'the token is not in the page');
    assert.ok(html.includes('src="dashboard.js"'));
    const script = await handle(get('/dashboard.js'), env, store, NOW);
    assert.equal(script.status, 200);
  });

  test('unknown routes and wrong methods get 404', async () => {
    assert.equal((await handle(get('/nope'), env, store, NOW)).status, 404);
    assert.equal((await handle(new Request('https://collector.test/collect', { method: 'GET' }), env, store, NOW)).status, 404);
  });
});

describe('the dashboard script cannot render stored text as markup', () => {
  test('it uses textContent and never innerHTML, eval or document.write', () => {
    assert.ok(DASHBOARD_JS.includes('textContent'));
    for (const bad of ['innerHTML', 'outerHTML', 'insertAdjacentHTML', 'document.write', 'eval(', 'new Function']) {
      assert.ok(!DASHBOARD_JS.includes(bad), bad);
    }
  });

  test('the static strings have no backtick or dollar-brace, so they are safe in the template literal', () => {
    for (const s of [DASHBOARD_HTML, DASHBOARD_JS]) {
      assert.ok(!s.includes('`'));
      assert.ok(!s.includes('${'));
    }
  });
});

describe('the SQL statements take values only as parameters', () => {
  test('no statement in the store has an interpolated value or a variable joined to its text', () => {
    const src = readFileSync(path.join(REPO, 'monitoring', 'src', 'store.mjs'), 'utf8');
    const sqlBlock = src.slice(src.indexOf('export const SQL'), src.indexOf('export class D1Store'));
    assert.ok(!sqlBlock.includes('${'), 'no template interpolation');
    // Strip the literal pieces; anything still joined with + is a variable being glued into the SQL.
    const joined = sqlBlock.replace(/'[^']*'/g, '');
    assert.ok(!/\+\s*[A-Za-z_]/.test(joined), 'no variable joined to SQL text');
    assert.ok(!/[A-Za-z_]\s*\+/.test(joined.replace(/^\s*export const SQL = \{/, '')), 'no variable before a +');
  });
});

describe('the alert script', () => {
  const alert = path.join(REPO, 'monitoring', 'alert.mjs');
  const run = (env) => {
    const clean = { ...process.env };
    delete clean.TELEMETRY_URL;
    delete clean.MONITOR_TOKEN;
    return spawnSync(process.execPath, [alert], { env: { ...clean, ...env }, encoding: 'utf8', timeout: 20000 });
  };

  test('with TELEMETRY_URL empty it does nothing and succeeds', () => {
    const res = run({});
    assert.equal(res.status, 0, res.stdout + res.stderr);
    assert.match(res.stdout, /not set/);
  });

  test('with a collector that answers, it passes under the limits and fails over them, without printing the token', async () => {
    let summary = { window: '1d', counts: { errors: 1 }, timings: [{ name: 'time_to_ready', count: 3, p50: 1, p95: 2, p99: 3 }] };
    let seenAuth = null;
    const server = http.createServer((req, res) => {
      seenAuth = req.headers.authorization;
      if (req.url !== '/api/summary?window=1d') { res.writeHead(404); res.end(); return; }
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify(summary));
    });
    await new Promise(r => server.listen(0, '127.0.0.1', r));
    const url = `http://127.0.0.1:${server.address().port}`;
    try {
      const ok = await runAsync({ TELEMETRY_URL: url, MONITOR_TOKEN: TOKEN, MAX_ERRORS_24H: '5' });
      assert.equal(ok.code, 0, ok.out);
      assert.equal(seenAuth, `Bearer ${TOKEN}`);
      assert.ok(!ok.out.includes(TOKEN), 'the token is not printed');

      summary = { ...summary, counts: { errors: 40 } };
      const bad = await runAsync({ TELEMETRY_URL: url, MONITOR_TOKEN: TOKEN, MAX_ERRORS_24H: '5' });
      assert.equal(bad.code, 1, bad.out);
      assert.match(bad.out, /ALERT: 40 errors/);

      summary = { window: '1d', counts: { errors: 0 }, timings: [{ name: 'sentence_to_sign', count: 9, p50: 1, p95: 2, p99: 30000 }] };
      const slow = await runAsync({ TELEMETRY_URL: url, MONITOR_TOKEN: TOKEN, MAX_P99_MS: '15000' });
      assert.equal(slow.code, 1);
      assert.match(slow.out, /sentence_to_sign p99/);
    } finally {
      await new Promise(r => server.close(r));
    }
  });

  test('a configured collector with no token fails, so the owner hears about it', () => {
    const res = run({ TELEMETRY_URL: 'http://127.0.0.1:9' });
    assert.equal(res.status, 1);
    assert.match(res.stdout, /MONITOR_TOKEN secret is not set/);
  });

  test('a collector address without https is refused, so the token is never sent in clear text', async () => {
    const res = await runAsync({ TELEMETRY_URL: 'http://collector.example.com', MONITOR_TOKEN: TOKEN });
    assert.equal(res.code, 1);
    assert.match(res.out, /must use https/);
    assert.ok(!res.out.includes(TOKEN));
  });

  test('a collector address that is not a valid URL fails without a request', () => {
    const res = run({ TELEMETRY_URL: 'not a url', MONITOR_TOKEN: TOKEN });
    assert.equal(res.status, 1);
    assert.match(res.stdout, /not a valid address/);
  });

  test('a collector that cannot be reached fails with the error name only', async () => {
    const res = await runAsync({ TELEMETRY_URL: 'http://127.0.0.1:9', MONITOR_TOKEN: TOKEN });
    assert.equal(res.code, 1);
    assert.match(res.out, /could not read the collector/);
  });
});

function runAsync(env) {
  return new Promise(resolve => {
    const clean = { ...process.env };
    delete clean.TELEMETRY_URL;
    delete clean.MONITOR_TOKEN;
    const child = spawn(process.execPath, [path.join(REPO, 'monitoring', 'alert.mjs')], { env: { ...clean, ...env } });
    let out = '';
    child.stdout.on('data', c => { out += c; });
    child.stderr.on('data', c => { out += c; });
    child.on('exit', code => resolve({ code, out }));
  });
}