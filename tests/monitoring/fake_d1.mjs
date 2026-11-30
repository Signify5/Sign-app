// A stand-in for the Cloudflare D1 binding, for the collector tests. It has the same calls the store uses:
// prepare(sql).bind(...).all() / .first() / .run(), and batch(statements). The SQL runs in Python's SQLite
// (see sqlite_bridge.py). Like D1, it refuses undefined parameters. Node built-ins only.

import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..', '..');
const BRIDGE = path.join(HERE, 'sqlite_bridge.py');
export const SCHEMA_FILE = path.join(REPO, 'monitoring', 'schema.sql');

export function pythonCommand() {
  return process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
}

class Statement {
  constructor(db, sql, params) {
    this.db = db;
    this.sql = sql;
    this.params = params;
  }

  bind(...params) {
    if (params.some(p => p === undefined)) throw new Error('D1: undefined is not a valid parameter; use null');
    return new Statement(this.db, this.sql, params);
  }

  async all() {
    const out = await this.db._call({ op: 'query', sql: this.sql, params: this.params });
    return { results: out.rows, success: true, meta: { changes: out.changes } };
  }

  async first() {
    const r = await this.all();
    return r.results[0] ?? null;
  }

  async run() {
    const r = await this.all();
    return { success: true, meta: r.meta };
  }
}

export class FakeD1 {
  constructor() {
    this.child = spawn(pythonCommand(), [BRIDGE], { stdio: ['pipe', 'pipe', 'pipe'] });
    this.nextId = 1;
    this.pending = new Map();
    this.buf = '';
    this.dead = null;
    this.stderr = '';
    this.child.stdout.setEncoding('utf8');
    this.child.stdout.on('data', chunk => {
      this.buf += chunk;
      let i;
      while ((i = this.buf.indexOf('\n')) >= 0) {
        const line = this.buf.slice(0, i);
        this.buf = this.buf.slice(i + 1);
        const msg = JSON.parse(line);
        const p = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (p) (msg.ok ? p.resolve(msg.results) : p.reject(new Error(msg.error)));
      }
    });
    this.child.stderr.setEncoding('utf8');
    this.child.stderr.on('data', chunk => { this.stderr += chunk; });
    this.child.on('exit', code => {
      this.dead = `python bridge exited (code ${code}): ${this.stderr.slice(-300)}`;
      for (const p of this.pending.values()) p.reject(new Error(this.dead));
      this.pending.clear();
    });
    this.child.stdin.on('error', () => {});
  }

  _call(req) {
    if (this.dead) return Promise.reject(new Error(this.dead));
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.child.stdin.write(JSON.stringify({ id, ...req }) + '\n');
    });
  }

  prepare(sql) {
    return new Statement(this, sql, []);
  }

  async batch(statements) {
    const stmts = statements.map(s => {
      if (s.params.some(p => p === undefined)) throw new Error('D1: undefined is not a valid parameter; use null');
      return { sql: s.sql, params: s.params };
    });
    const out = await this._call({ op: 'batch', stmts });
    return out.rows.map(rows => ({ results: rows, success: true, meta: {} }));
  }

  async exec(sql) {
    return this._call({ op: 'script', sql });
  }

  async loadSchema() {
    return this.exec(readFileSync(SCHEMA_FILE, 'utf8'));
  }

  close() {
    this.child.stdin.end();
  }
}

export async function openDatabase() {
  const db = new FakeD1();
  await db.loadSchema();
  return db;
}
