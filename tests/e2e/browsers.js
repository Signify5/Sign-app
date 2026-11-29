'use strict';
// Finds an installed Chrome or Edge. CHROME_PATH or EDGE_PATH overrides the search.
// Searches the standard install locations and PATH; no user-specific paths are written here.

const fs = require('fs');
const path = require('path');

function onPath(names) {
  const dirs = (process.env.PATH || '').split(path.delimiter).filter(Boolean);
  for (const name of names) {
    for (const dir of dirs) {
      const file = path.join(dir, name);
      if (fs.existsSync(file)) return file;
    }
  }
  return null;
}

function candidates(kind) {
  const pf = process.env.ProgramFiles || 'C:\\Program Files';
  const pf86 = process.env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)';
  const local = process.env.LOCALAPPDATA || '';
  if (process.platform === 'win32') {
    if (kind === 'edge') return [
      path.join(pf86, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
      path.join(pf, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
    ];
    return [
      path.join(pf, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      path.join(pf86, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      path.join(local, 'Google', 'Chrome', 'Application', 'chrome.exe'),
    ];
  }
  if (process.platform === 'darwin') {
    if (kind === 'edge') return ['/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge'];
    return ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'];
  }
  if (kind === 'edge') {
    const edge = onPath(['microsoft-edge', 'microsoft-edge-stable']);
    return edge ? [edge] : [];
  }
  // ubuntu-latest runners ship Google Chrome, which installs /usr/bin/google-chrome.
  const chrome = onPath(['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser']);
  return ['/usr/bin/google-chrome', '/usr/bin/google-chrome-stable', chrome].filter(Boolean);
}

// kind: 'chrome' or 'edge'. Returns an absolute path, or throws with what was searched.
function findBrowser(kind) {
  const override = process.env[kind === 'edge' ? 'EDGE_PATH' : 'CHROME_PATH'];
  if (override) {
    if (!fs.existsSync(override)) throw new Error(`${kind} path from environment does not exist: ${override}`);
    return override;
  }
  const found = candidates(kind).find(file => file && fs.existsSync(file));
  if (!found) {
    throw new Error(`no ${kind} found; set ${kind === 'edge' ? 'EDGE_PATH' : 'CHROME_PATH'} to the executable`);
  }
  return found;
}

module.exports = { findBrowser };
