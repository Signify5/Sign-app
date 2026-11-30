-- Schema for the Signify collector (Cloudflare D1, SQLite). Apply once with:
--   npx wrangler d1 execute signify-telemetry --remote --file=schema.sql
-- Every statement is idempotent, so running it again is harmless.

CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  received_at INTEGER NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('event', 'timing', 'error', 'log')),
  name TEXT NOT NULL,
  value REAL,
  level TEXT,
  message TEXT,
  fingerprint TEXT,
  props TEXT,
  trace TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS events_received ON events (received_at);
CREATE INDEX IF NOT EXISTS events_kind_received ON events (kind, received_at);

-- One row per minute: how many report batches arrived. Used for the global rate limit. No IP addresses are stored.
CREATE TABLE IF NOT EXISTS rate_windows (
  win INTEGER PRIMARY KEY,
  n INTEGER NOT NULL
);

-- One row per UTC day: how many event rows were stored that day. Used for the daily cap (DAILY_ROW_CAP).
CREATE TABLE IF NOT EXISTS daily_rows (
  day INTEGER PRIMARY KEY,
  n INTEGER NOT NULL
);
