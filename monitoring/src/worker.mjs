// Cloudflare Worker: the collector. Routes:
//   POST /collect          reports from the site (only from ALLOWED_ORIGIN; batch size and shape checked, then the
//                          per-minute and per-day limits; a refused batch is never stored)
//   GET  /api/summary      counts, grouped errors, recent logs and timing percentiles (Bearer DASHBOARD_TOKEN)
//   GET  /dashboard        the dashboard page (no data in it; it asks for the token)
//   GET  /dashboard.js     the dashboard script
// A daily scheduled run deletes events older than 30 days. See docs/monitoring-service.md.

import {
  DAILY_ROW_CAP_DEFAULT, MAX_BODY_BYTES, RATE_PER_MINUTE_DEFAULT, RETENTION_MS, bearerToken, buildSummary, dayOf,
  parseBatch, rateWindow, secondsToNextDay, tokenMatches, windowStart,
} from './core.mjs';
import { D1Store } from './store.mjs';
import { DASHBOARD_HTML, DASHBOARD_JS } from './dashboard.mjs';

const NO_STORE = { 'cache-control': 'no-store', 'x-content-type-options': 'nosniff', 'referrer-policy': 'no-referrer' };
const DASHBOARD_CSP = "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; connect-src 'self'; " +
  "base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

function json(body, status = 200, extra = {}) {
  return new Response(JSON.stringify(body), {
    status, headers: { 'content-type': 'application/json; charset=utf-8', ...NO_STORE, ...extra },
  });
}

function asset(text, type) {
  return new Response(text, {
    headers: { 'content-type': type, ...NO_STORE, 'content-security-policy': DASHBOARD_CSP, 'x-frame-options': 'DENY' },
  });
}

// Reads the body, but stops as soon as it is over the limit. Returns null when it is too big.
async function readCapped(request, max) {
  if (!request.body) return '';
  const reader = request.body.getReader();
  const chunks = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > max) {
      await reader.cancel();
      return null;
    }
    chunks.push(value);
  }
  const all = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    all.set(c, offset);
    offset += c.byteLength;
  }
  return new TextDecoder().decode(all);
}

async function collect(request, env, store, now) {
  const origin = request.headers.get('origin');
  if (!env.ALLOWED_ORIGIN || origin !== env.ALLOWED_ORIGIN) return json({ error: 'origin not allowed' }, 403);
  const type = (request.headers.get('content-type') || '').toLowerCase();
  if (!type.startsWith('text/plain') && !type.startsWith('application/json')) return json({ error: 'content type' }, 415);
  if (Number(request.headers.get('content-length') || 0) > MAX_BODY_BYTES) return json({ error: 'too large' }, 413);
  const text = await readCapped(request, MAX_BODY_BYTES);
  if (text === null) return json({ error: 'too large' }, 413);

  // Checked before anything is written, so a refused batch costs no storage writes. Malformed bodies are refused
  // first, so they use up no part of the minute's budget.
  const batch = parseBatch(text);
  if (!batch.ok) return json({ error: batch.error }, batch.status);

  const limit = Number(env.RATE_PER_MINUTE) || RATE_PER_MINUTE_DEFAULT;
  if (!(await store.allowMinute(rateWindow(now), limit))) return json({ error: 'rate limit' }, 429, { 'retry-after': '60' });

  const dayCap = Number(env.DAILY_ROW_CAP) || DAILY_ROW_CAP_DEFAULT;
  const today = await store.rowsOn(dayOf(now));
  if (today + batch.rows.length > dayCap) {
    return json({ error: 'daily limit' }, 429, { 'retry-after': String(secondsToNextDay(now)) });
  }

  await store.insertEvents(batch.rows, now, batch.trace);
  return new Response(null, { status: 204, headers: { 'access-control-allow-origin': origin, ...NO_STORE } });
}

async function summary(request, env, store, now, url) {
  if (!env.DASHBOARD_TOKEN) return json({ error: 'dashboard token is not set' }, 503);
  if (!tokenMatches(bearerToken(request.headers.get('authorization')), env.DASHBOARD_TOKEN)) {
    return json({ error: 'unauthorized' }, 401, { 'www-authenticate': 'Bearer' });
  }
  const name = url.searchParams.get('window') || '1d';
  const since = windowStart(now, name);
  if (since === null) return json({ error: 'window must be 1d, 7d or 30d' }, 400);
  const rows = await store.summaryRows(since);
  return json(buildSummary({ now, window: name, since, ...rows }));
}

// The whole router. Takes the store as an argument so tests can run it against a local SQLite database.
export async function handle(request, env, store, now = Date.now()) {
  const url = new URL(request.url);
  if (request.method === 'POST' && url.pathname === '/collect') return collect(request, env, store, now);
  if (request.method === 'GET' && url.pathname === '/api/summary') return summary(request, env, store, now, url);
  if (request.method === 'GET' && url.pathname === '/dashboard') return asset(DASHBOARD_HTML, 'text/html; charset=utf-8');
  if (request.method === 'GET' && url.pathname === '/dashboard.js') return asset(DASHBOARD_JS, 'text/javascript; charset=utf-8');
  return json({ error: 'not found' }, 404);
}

// Deletes what is older than the retention period. Returns the number of event rows removed.
export async function runRetention(store, now = Date.now()) {
  return store.deleteBefore(now - RETENTION_MS);
}

export default {
  async fetch(request, env) {
    try {
      return await handle(request, env, new D1Store(env.DB), Date.now());
    } catch (err) {
      // Only the error's name is logged: a message could contain something a visitor typed.
      console.error('collector error', err && err.name);
      return json({ error: 'server error' }, 500);
    }
  },
  async scheduled(controller, env) {
    const removed = await runRetention(new D1Store(env.DB), Date.now());
    console.log(`retention: removed ${removed} event rows older than 30 days`);
  },
};
