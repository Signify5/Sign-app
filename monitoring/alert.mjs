// Alert check, run by .github/workflows/monitoring-alert.yml every hour. Exit 1 makes the workflow run fail, and
// GitHub then emails the account that owns the schedule. Node 18 or later, no packages.
//
// Environment:
//   TELEMETRY_URL   collector address (repository variable). Empty: not configured, nothing is checked, exit 0.
//   MONITOR_TOKEN   the dashboard token (repository secret). Required when TELEMETRY_URL is set.
//   MAX_ERRORS_24H  fail when the last 24 hours have more errors than this (default 25).
//   MAX_P99_MS      fail when any timing's p99 is above this many milliseconds (default 15000).
// TELEMETRY_URL must be https (plain http is accepted only for localhost, for tests).

import { evaluateAlert } from './src/core.mjs';

function stop(message, code) {
  console.log(message);
  process.exit(code);
}

async function main() {
  const base = (process.env.TELEMETRY_URL || '').trim().replace(/\/+$/, '');
  if (!base) stop('Monitoring alert: TELEMETRY_URL is not set, so there is no collector to check. Nothing was checked.', 0);

  const token = process.env.MONITOR_TOKEN || '';
  if (!token) stop('Monitoring alert: the MONITOR_TOKEN secret is not set, so the collector cannot be read.', 1);

  // The token goes in a header, so it must not travel in clear text. Plain http is allowed only for this machine.
  let target;
  try {
    target = new URL(base);
  } catch {
    stop('Monitoring alert: TELEMETRY_URL is not a valid address.', 1);
  }
  const loopback = ['localhost', '127.0.0.1', '[::1]'].includes(target.hostname);
  if (target.protocol !== 'https:' && !(target.protocol === 'http:' && loopback)) {
    stop('Monitoring alert: TELEMETRY_URL must use https, so the token is not sent in clear text.', 1);
  }

  const maxErrors = Number(process.env.MAX_ERRORS_24H || 25);
  const maxP99Ms = Number(process.env.MAX_P99_MS || 15000);
  if (!Number.isFinite(maxErrors) || !Number.isFinite(maxP99Ms)) stop('Monitoring alert: MAX_ERRORS_24H and MAX_P99_MS must be numbers.', 1);

  let summary;
  try {
    const res = await fetch(base + '/api/summary?window=1d', {
      headers: { authorization: 'Bearer ' + token }, cache: 'no-store', redirect: 'error',
    });
    if (!res.ok) stop(`Monitoring alert: the collector answered HTTP ${res.status}. Check the token and the collector.`, 1);
    summary = await res.json();
  } catch (err) {
    stop(`Monitoring alert: could not read the collector (${err && err.name ? err.name : 'error'}).`, 1);
  }

  const result = evaluateAlert(summary, { maxErrors, maxP99Ms });
  const timings = summary.timings.map(t => `${t.name}: n=${t.count} p50=${t.p50} p95=${t.p95} p99=${t.p99}`);
  console.log(`Errors in the last 24 hours: ${summary.counts.errors} (limit ${maxErrors}).`);
  for (const line of timings) console.log(line);
  if (result.ok) stop('Monitoring alert: within the limits.', 0);
  for (const p of result.problems) console.log('ALERT: ' + p);
  stop('Monitoring alert: a limit was passed.', 1);
}

main();
