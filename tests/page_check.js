'use strict';
// Browser-free smoke test for a built Signify page.
// Usage: node tests/page_check.js <path to built index.html>
// Prints one JSON line and exits 1 when a check fails.
// The inline scripts run in a vm context with a small DOM stub, so no browser is needed.
// The stub is enough to load the page and to dispatch the 'signed' event the site uses to show text.

const fs = require('fs');
const vm = require('vm');

const file = process.argv[2];
if (!file) {
  console.error('usage: node tests/page_check.js <index.html>');
  process.exit(2);
}
const html = fs.readFileSync(file, 'utf8');

// Inline scripts only: skip external src= tags and JSON-LD.
const scripts = [...html.matchAll(/<script(\s[^>]*)?>([\s\S]*?)<\/script>/g)]
  .filter(m => !/\ssrc=/.test(m[1] || '') && !/type="application\/ld\+json"/.test(m[1] || ''))
  .map(m => m[2]);

// A callable, property-permissive stub. Any unknown property is another stub.
function makeStub(props) {
  const bag = Object.assign({}, props || {});
  return new Proxy(function () {}, {
    get(_t, key) {
      if (key === Symbol.iterator) return function* () {};
      if (key === 'then') return undefined;
      if (key === Symbol.toPrimitive) return () => '';
      if (!(key in bag)) bag[key] = makeStub();
      return bag[key];
    },
    set(_t, key, value) { bag[key] = value; return true; },
    apply() { return makeStub(); },
  });
}

const elements = {};
const listeners = {};
const document = {
  getElementById(id) {
    if (!elements[id]) {
      elements[id] = makeStub({ textContent: '', innerHTML: '', value: '', disabled: false, hidden: false, children: [] });
    }
    return elements[id];
  },
  querySelector() { return makeStub(); },
  querySelectorAll() { return []; },
  addEventListener(type, fn) { (listeners[type] = listeners[type] || []).push(fn); },
  createElement() { return makeStub(); },
  dispatchEvent() { return true; },
};

const sandbox = {
  document,
  console: { log() {}, warn() {}, error() {} },
  setTimeout: () => 0,
  clearTimeout() {},
  setInterval: () => 0,
  clearInterval() {},
  requestAnimationFrame: () => 0,
  Event: function () {},
  CustomEvent: function () {},
  AbortController: function () { this.signal = {}; this.abort = () => {}; },
  fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }),
  THREE: makeStub(),
};
sandbox.window = sandbox;
sandbox.self = sandbox;
const ctx = vm.createContext(sandbox);

const syntaxErrors = [];
const runErrors = [];
scripts.forEach((src, i) => {
  let script;
  try {
    script = new vm.Script(src, { filename: `inline-${i}.js` });
  } catch (e) {
    syntaxErrors.push(`inline-${i}: ${e.message}`);
    return;
  }
  try {
    script.runInContext(ctx);
  } catch (e) {
    runErrors.push(`inline-${i}: ${e && e.message}`);
  }
});

// Feed a hostile sentence through the same event the page uses after a sentence is signed.
const hostile = '<img src=x onerror=alert(1)> Tom & "Jerry" <script>x</script>';
(listeners.signed || []).forEach(fn => {
  try {
    fn({ detail: { text: hostile, nlp: null, result: { items: [] } } });
  } catch (e) {
    runErrors.push(`signed: ${e && e.message}`);
  }
});

const engHtml = String(document.getElementById('eng').innerHTML);
const escaped = !/<img|<script/.test(engHtml) && engHtml.includes('&lt;img') && engHtml.includes('&amp;');

const report = {
  scripts: scripts.length,
  syntaxErrors,
  runErrors,
  signedHandlers: (listeners.signed || []).length,
  engEscaped: escaped,
  engHtml: engHtml.slice(0, 300),
};
const ok = syntaxErrors.length === 0 && runErrors.length === 0 && scripts.length > 0 && escaped && report.signedHandlers > 0;
report.ok = ok;
console.log(JSON.stringify(report));
process.exit(ok ? 0 : 1);
