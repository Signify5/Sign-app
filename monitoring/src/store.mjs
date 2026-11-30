// Storage for the collector, on Cloudflare D1 (SQLite). Every statement below is a constant with ? placeholders:
// no value from a request is ever put into the SQL text. Schema: monitoring/schema.sql.

import { LIST_LIMIT, MAX_TIMING_ROWS, dayOf } from './core.mjs';

export const SQL = {
  insertEvent:
    'INSERT INTO events (received_at, kind, name, value, level, message, fingerprint, props, trace) ' +
    'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
  bumpWindow:
    'INSERT INTO rate_windows (win, n) VALUES (?, 1) ON CONFLICT(win) DO UPDATE SET n = n + 1 RETURNING n',
  readWindow: 'SELECT n FROM rate_windows WHERE win = ?',
  readDay: 'SELECT n FROM daily_rows WHERE day = ?',
  addDay:
    'INSERT INTO daily_rows (day, n) VALUES (?, ?) ON CONFLICT(day) DO UPDATE SET n = n + excluded.n',
  deleteDays: 'DELETE FROM daily_rows WHERE day < ?',
  countByName:
    'SELECT kind, name, COUNT(*) AS n FROM events WHERE received_at >= ? GROUP BY kind, name',
  errorGroups:
    'SELECT fingerprint, name, message, COUNT(*) AS n, MAX(received_at) AS last_seen FROM events ' +
    'WHERE kind = ? AND received_at >= ? GROUP BY fingerprint, name, message ORDER BY n DESC LIMIT ?',
  recentLogs:
    'SELECT received_at, level, name, message, props FROM events ' +
    'WHERE kind = ? AND received_at >= ? ORDER BY id DESC LIMIT ?',
  timingValues:
    'SELECT name, value FROM events WHERE kind = ? AND received_at >= ? ORDER BY id DESC LIMIT ?',
  deleteEvents: 'DELETE FROM events WHERE received_at < ?',
  deleteWindows: 'DELETE FROM rate_windows WHERE win < ?',
};

export class D1Store {
  constructor(db) {
    this.db = db;
  }

  // One row per event, and the day's count, written in a single batch (D1 runs a batch as one transaction).
  async insertEvents(rows, receivedAt, trace) {
    if (!rows.length) return 0;
    const stmts = rows.map(r => this.db.prepare(SQL.insertEvent).bind(
      receivedAt, r.kind, r.name, r.value, r.level, r.message, r.fingerprint,
      r.props ? JSON.stringify(r.props) : null, trace,
    ));
    stmts.push(this.db.prepare(SQL.addDay).bind(dayOf(receivedAt), rows.length));
    await this.db.batch(stmts);
    return rows.length;
  }

  // Event rows stored so far on one UTC day.
  async rowsOn(day) {
    const row = await this.db.prepare(SQL.readDay).bind(day).first();
    return Number(row?.n ?? 0);
  }

  // Takes one batch from this minute's budget. Returns false, and writes nothing, when the minute is already full.
  // The count is global, not per visitor: no IP address is kept.
  async allowMinute(win, limit) {
    const row = await this.db.prepare(SQL.readWindow).bind(win).first();
    if (Number(row?.n ?? 0) >= limit) return false;
    await this.db.prepare(SQL.bumpWindow).bind(win).first();
    return true;
  }

  async summaryRows(since) {
    const [countRows, errorRows, logRows, timingRows] = await Promise.all([
      this.db.prepare(SQL.countByName).bind(since).all(),
      this.db.prepare(SQL.errorGroups).bind('error', since, LIST_LIMIT).all(),
      this.db.prepare(SQL.recentLogs).bind('log', since, LIST_LIMIT).all(),
      this.db.prepare(SQL.timingValues).bind('timing', since, MAX_TIMING_ROWS + 1).all(),
    ]);
    const timings = timingRows.results;
    return {
      countRows: countRows.results,
      errorRows: errorRows.results,
      logRows: logRows.results,
      timingRows: timings.slice(0, MAX_TIMING_ROWS),
      timingTruncated: timings.length > MAX_TIMING_ROWS,
    };
  }

  // Retention: removes events, rate windows and daily counts older than the cutoff. Returns the number of event rows removed.
  async deleteBefore(cutoff) {
    const removed = await this.db.prepare(SQL.deleteEvents).bind(cutoff).run();
    await this.db.prepare(SQL.deleteWindows).bind(cutoff).run();
    await this.db.prepare(SQL.deleteDays).bind(dayOf(cutoff)).run();
    return Number(removed?.meta?.changes ?? 0);
  }
}
