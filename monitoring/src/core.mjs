// Signify's own collector: the logic that does not touch Cloudflare, so it runs in the Worker and in tests.
// No npm packages. Names and rules here must match gloss_to_asl/assets/hand/telemetry.js (a test checks this).

export const VERSION = 1;
export const MAX_BODY_BYTES = 16 * 1024;
export const MAX_EVENTS = 50;
export const RETENTION_DAYS = 30;
export const RETENTION_MS = RETENTION_DAYS * 86400000;
export const RATE_WINDOW_MS = 60000;
export const RATE_PER_MINUTE_DEFAULT = 600;
export const WINDOWS = { '1d': 86400000, '7d': 7 * 86400000, '30d': 30 * 86400000 };
// Timing rows read per summary: the newest ones, so a cut-off summary still shows the latest data.
export const MAX_TIMING_ROWS = 10000;
// Most event rows the collector stores per UTC day. Keeps the free D1 write quota from running out on a flood.
export const DAILY_ROW_CAP_DEFAULT = 20000;
export const DAY_MS = 86400000;
export const MAX_TIMING_MS = 600000;
export const LIST_LIMIT = 50;

// The only names the collector accepts, per kind. Anything else is dropped.
export const NAMES = {
  event: ['page_view', 'sentence_signed', 'mic_start', 'style_change', 'speed_change'],
  timing: ['time_to_ready', 'sign_file_download', 'first_sign_shown', 'sentence_to_sign'],
  error: ['js_error', 'js_rejection', 'player_start_failed', 'sign_file_failed'],
  log: ['player_ready', 'speech_error', 'nlp_unavailable'],
};
const KINDS = Object.keys(NAMES);
const LEVELS = ['info', 'warn', 'error'];
const PROP_KEY = /^[a-z_]{1,20}$/;
// Property text is a short word (a code, a style name, a file name). Spaces are not allowed, so a sentence cannot fit.
const PROP_TEXT = /^[A-Za-z0-9_.:-]{0,40}$/;
const TRACE = /^[0-9a-f]{16}$/;

// Removes web addresses and quoted text, control characters and long runs, then caps the length.
export function scrubMessage(text) {
  let t = String(text ?? '');
  t = t.replace(/[a-z][a-z0-9+.-]*:\/\/\S*/gi, '[link]');
  t = t.replace(/"[^"]*"|'[^']*'|`[^`]*`|\u2018[^\u2019]*\u2019|\u201c[^\u201d]*\u201d/g, '[text]');
  t = t.replace(/[\u0000-\u001f\u007f-\u009f]/g, ' ').replace(/\s+/g, ' ').trim();
  return t.slice(0, 160);
}

export function fingerprint(text) {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

// Keeps only short, safe properties. Returns null when none are left.
export function cleanProps(props) {
  if (!props || typeof props !== 'object' || Array.isArray(props)) return null;
  const out = {};
  let n = 0;
  for (const [key, value] of Object.entries(props)) {
    if (n >= 6) break;
    if (!PROP_KEY.test(key)) continue;
    if (typeof value === 'number' && Number.isFinite(value) && Math.abs(value) <= 1e6) {
      out[key] = Math.round(value * 10) / 10;
      n += 1;
    } else if (typeof value === 'string' && PROP_TEXT.test(value)) {
      out[key] = value;
      n += 1;
    }
  }
  return n ? out : null;
}

// Checks one event. Returns { ok: true, row } or { ok: false, reason }.
export function validateEvent(e) {
  const reject = reason => ({ ok: false, reason });
  if (!e || typeof e !== 'object' || Array.isArray(e)) return reject('not an object');
  if (!KINDS.includes(e.kind)) return reject('kind');
  if (typeof e.name !== 'string' || !NAMES[e.kind].includes(e.name)) return reject('name');
  const row = { kind: e.kind, name: e.name, value: null, level: null, message: null, fingerprint: null, props: cleanProps(e.props) };
  if (e.kind === 'timing') {
    if (typeof e.value !== 'number' || !Number.isFinite(e.value) || e.value < 0 || e.value > MAX_TIMING_MS) return reject('value');
    row.value = Math.round(e.value * 10) / 10;
  }
  if (e.kind === 'log') {
    if (!LEVELS.includes(e.level)) return reject('level');
    row.level = e.level;
    row.message = scrubMessage(e.message) || null;
  }
  if (e.kind === 'error') {
    row.message = scrubMessage(e.message);
    row.fingerprint = fingerprint(`${e.name}|${row.props?.where ?? ''}|${row.message}`);
  }
  return { ok: true, row };
}

// Checks a whole request body. Returns { ok: true, trace, rows, rejected } or { ok: false, status, error }.
export function parseBatch(text) {
  const fail = (status, error) => ({ ok: false, status, error });
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    return fail(400, 'body is not JSON');
  }
  if (!data || typeof data !== 'object' || data.v !== VERSION) return fail(400, 'unsupported version');
  if (typeof data.trace !== 'string' || !TRACE.test(data.trace)) return fail(400, 'bad trace id');
  if (!Array.isArray(data.events) || data.events.length < 1 || data.events.length > MAX_EVENTS) {
    return fail(400, `events must be a list of 1 to ${MAX_EVENTS}`);
  }
  const rows = [];
  let rejected = 0;
  for (const e of data.events) {
    const r = validateEvent(e);
    if (r.ok) rows.push(r.row);
    else rejected += 1;
  }
  if (!rows.length) return fail(400, 'no valid events');
  return { ok: true, trace: data.trace, rows, rejected };
}

export function bearerToken(header) {
  const m = /^Bearer ([A-Za-z0-9_-]{16,256})$/.exec(header || '');
  return m ? m[1] : null;
}

// Compares in constant time over the longer of the two strings. An unset or short secret never matches.
export function tokenMatches(given, expected) {
  if (typeof given !== 'string' || typeof expected !== 'string' || expected.length < 16) return false;
  const enc = new TextEncoder();
  const a = enc.encode(given);
  const b = enc.encode(expected);
  let diff = a.length ^ b.length;
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) diff |= (a[i] ?? 0) ^ (b[i] ?? 0);
  return diff === 0;
}

// Nearest-rank percentile of an ascending array.
export function percentile(sorted, p) {
  if (!sorted.length) return null;
  const rank = Math.ceil((p / 100) * sorted.length);
  return sorted[Math.min(sorted.length, Math.max(1, rank)) - 1];
}

export function timingStats(rows) {
  const byName = new Map();
  for (const { name, value } of rows) {
    if (!byName.has(name)) byName.set(name, []);
    byName.get(name).push(value);
  }
  return [...byName.entries()]
    .map(([name, values]) => {
      values.sort((x, y) => x - y);
      return { name, count: values.length, p50: percentile(values, 50), p95: percentile(values, 95), p99: percentile(values, 99) };
    })
    .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
}

export function windowStart(now, name) {
  return Object.prototype.hasOwnProperty.call(WINDOWS, name) ? now - WINDOWS[name] : null;
}

export function rateWindow(now) {
  return Math.floor(now / RATE_WINDOW_MS) * RATE_WINDOW_MS;
}

// The UTC day number, used as the key of the daily row count.
export function dayOf(now) {
  return Math.floor(now / DAY_MS);
}

// Seconds until the next UTC day starts (for the Retry-After header of a daily-limit refusal).
export function secondsToNextDay(now) {
  return Math.max(1, Math.ceil(((dayOf(now) + 1) * DAY_MS - now) / 1000));
}

function parseProps(text) {
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

// Turns the rows read by the store into the summary the dashboard and the alert use.
export function buildSummary({ now, window, since, countRows, errorRows, logRows, timingRows, timingTruncated }) {
  const counts = { page_view: 0, sentence_signed: 0, mic_start: 0, style_change: 0, speed_change: 0, errors: 0, logs: 0 };
  for (const r of countRows) {
    if (r.kind === 'event' && r.name in counts) counts[r.name] += Number(r.n);
    if (r.kind === 'error') counts.errors += Number(r.n);
    if (r.kind === 'log') counts.logs += Number(r.n);
  }
  return {
    generated_at: now,
    window,
    since,
    counts,
    errors: errorRows.map(r => ({
      name: r.name, message: r.message, fingerprint: r.fingerprint, count: Number(r.n), last_seen: Number(r.last_seen),
    })),
    logs: logRows.map(r => ({
      received_at: Number(r.received_at), level: r.level, name: r.name, message: r.message, props: parseProps(r.props),
    })),
    timings: timingStats(timingRows),
    timings_truncated: !!timingTruncated,
  };
}

// Alert rule: fails when there are more errors than maxErrors, or any timing's p99 is above maxP99Ms.
export function evaluateAlert(summary, { maxErrors, maxP99Ms }) {
  const problems = [];
  if (summary.counts.errors > maxErrors) {
    problems.push(`${summary.counts.errors} errors in the last ${summary.window} (limit ${maxErrors})`);
  }
  for (const t of summary.timings) {
    if (t.p99 !== null && t.p99 > maxP99Ms) problems.push(`${t.name} p99 is ${t.p99} ms (limit ${maxP99Ms} ms)`);
  }
  return { ok: problems.length === 0, problems };
}