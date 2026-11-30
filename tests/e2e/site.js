'use strict';
// Builds the site the same way the deploy job does, then serves it on localhost
// under /Sign-app/, the path GitHub Pages uses. Node built-ins only.

const { spawnSync } = require('child_process');
const fs = require('fs');
const http = require('http');
const os = require('os');
const path = require('path');

const REPO = path.resolve(__dirname, '..', '..');
const MOUNT = '/Sign-app/';

const TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json',
  '.bin': 'application/octet-stream',
  '.png': 'image/png',
  '.xml': 'application/xml; charset=utf-8',
  '.svg': 'image/svg+xml',
};

function pythonCommand() {
  return process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
}

// Runs: python -m gloss_to_asl.library --from-pack --web <dir>, as the deploy job does.
// telemetryUrl: the value of TELEMETRY_URL for this build. Leave it undefined for a build with no collector
// (the variable is removed from the environment, so nothing inherited from the shell can turn it on).
function buildSite({ telemetryUrl } = {}) {
  const out = fs.mkdtempSync(path.join(os.tmpdir(), 'signify-site-'));
  const web = path.join(out, 'web');
  const env = { ...process.env };
  if (telemetryUrl === undefined) delete env.TELEMETRY_URL;
  else env.TELEMETRY_URL = telemetryUrl;
  const res = spawnSync(pythonCommand(), [
    '-m', 'gloss_to_asl.library', '--from-pack', '--web', web,
    '-o', path.join(out, 'library.html'),
  ], { cwd: REPO, encoding: 'utf8', timeout: 600000, env });
  if (res.error) throw new Error(`could not start ${pythonCommand()}: ${res.error.message}`);
  if (res.status !== 0) throw new Error(`site build failed (exit ${res.status}): ${(res.stderr || '').slice(-1500)}`);
  for (const name of ['index.html', 'privacy.html', 'terms.html']) {
    if (!fs.existsSync(path.join(web, name))) throw new Error(`build did not write ${name}`);
  }
  return { web, dir: out, telemetryUrl };
}

// The sign pack is split in two files, listed in the page's LIB json as parts: [{"url":"<file>?v=<hash>",...},...].
// The first part is the core signs (needed to sign anything), the last is every other sign.
// Reading the names from the page keeps the checks independent of the exact file names.
function signPackFiles(web) {
  const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');
  const m = /LIB=(\{.*\}),BODYRIG=/.exec(html);
  if (!m) throw new Error('LIB json not found in built index.html');
  const lib = JSON.parse(m[1]);
  if (!Array.isArray(lib.parts) || lib.parts.length < 2) {
    throw new Error(`expected LIB.parts with at least two sign files, got ${JSON.stringify(lib.parts && lib.parts.length)}`);
  }
  const names = lib.parts.map(p => String(p && p.url).split('?')[0]);
  for (const name of names) {
    if (!name.endsWith('.bin') || !fs.existsSync(path.join(web, name))) throw new Error(`sign part is not a built file: ${name}`);
  }
  return { core: names[0], rest: names[names.length - 1], all: names };
}

// Serves the built folder at http://127.0.0.1:<port>/Sign-app/ and returns { baseUrl, close }.
function serve(web) {
  const root = path.resolve(web);
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1');
    if (url.pathname === '/') {
      res.writeHead(302, { Location: MOUNT });
      res.end();
      return;
    }
    if (!url.pathname.startsWith(MOUNT)) {
      res.writeHead(404, { 'Content-Type': 'text/plain' });
      res.end('not found');
      return;
    }
    let rel = decodeURIComponent(url.pathname.slice(MOUNT.length));
    if (rel === '' || rel.endsWith('/')) rel += 'index.html';
    const file = path.join(root, rel);
    if (file !== root && !file.startsWith(root + path.sep)) {
      res.writeHead(403);
      res.end();
      return;
    }
    fs.readFile(file, (err, data) => {
      if (err) {
        res.writeHead(404, { 'Content-Type': 'text/plain' });
        res.end('not found');
        return;
      }
      res.writeHead(200, { 'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream', 'Cache-Control': 'no-store' });
      res.end(data);
    });
  });
  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      resolve({
        baseUrl: `http://127.0.0.1:${port}${MOUNT}`,
        close: () => new Promise(done => server.close(() => done())),
      });
    });
  });
}

module.exports = { REPO, buildSite, signPackFiles, serve };
