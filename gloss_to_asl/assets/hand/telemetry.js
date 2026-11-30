/* Signify's own usage and error reports. Included in the website only when the build has TELEMETRY_URL set
   (see docs/monitoring-service.md and the privacy page). ASCII only. Never sends sentence text.

   Rules this file keeps:
   - Nothing is sent until the visitor passes the age check (allow() is called by the page at that point).
     Before that, up to 50 reports may wait in memory. They are sent after a pass, and dropped if there is none.
   - Do Not Track or Global Privacy Control turns everything off: nothing is kept and nothing is sent.
   - Only the names listed below are accepted. Property values must be short, safe words or numbers, so free
     text cannot get in. Error and log messages have web addresses and quoted text removed.
   - A failed send is dropped. It is never retried, and it never throws into the page.
   - The trace id is random for each page load. It is kept in memory only, never in storage. */
(function () {
  'use strict';
  var CFG = window.SIGNIFY_TELEMETRY || {};
  var BASE = typeof CFG.url === 'string' ? CFG.url.replace(/\/+$/, '') : '';
  var NAMES = {
    event: ['page_view', 'sentence_signed', 'mic_start', 'style_change', 'speed_change'],
    timing: ['time_to_ready', 'sign_file_download', 'first_sign_shown', 'sentence_to_sign'],
    error: ['js_error', 'js_rejection', 'player_start_failed', 'sign_file_failed'],
    log: ['player_ready', 'speech_error', 'nlp_unavailable']
  };
  var QUEUE_MAX = 50, BATCH_MAX = 20, FLUSH_MS = 2000;
  // off: Do Not Track or Global Privacy Control is on. Then nothing is kept at all.
  var off = optedOut(), allowed = false, queue = [], timer = null, trace = newTrace();

  function newTrace() {
    var b = new Uint8Array(8), s = '', i;
    if (window.crypto && window.crypto.getRandomValues) window.crypto.getRandomValues(b);
    else for (i = 0; i < 8; i++) b[i] = Math.floor(Math.random() * 256);
    for (i = 0; i < 8; i++) s += ('0' + b[i].toString(16)).slice(-2);
    return s;
  }

  function optedOut() {
    var n = window.navigator || {};
    return n.doNotTrack === '1' || window.doNotTrack === '1' || n.msDoNotTrack === '1' || n.globalPrivacyControl === true;
  }

  // Removes web addresses and quoted text (quoted text may be something the visitor typed), then caps the length.
  function scrub(s) {
    s = String(s == null ? '' : s);
    s = s.replace(/[a-z][a-z0-9+.-]*:\/\/\S*/gi, '[link]');
    s = s.replace(/"[^"]*"|'[^']*'|`[^`]*`|\u2018[^\u2019]*\u2019|\u201c[^\u201d]*\u201d/g, '[text]');
    s = s.replace(/[\u0000-\u001f\u007f-\u009f]/g, ' ').replace(/\s+/g, ' ').trim();
    return s.slice(0, 160);
  }

  function clean(props) {
    var out = {}, n = 0, k, v;
    if (!props || typeof props !== 'object') return undefined;
    for (k in props) {
      if (!Object.prototype.hasOwnProperty.call(props, k) || n >= 6 || !/^[a-z_]{1,20}$/.test(k)) continue;
      v = props[k];
      if (typeof v === 'number' && isFinite(v) && Math.abs(v) <= 1e6) { out[k] = Math.round(v * 10) / 10; n++; }
      else if (typeof v === 'string' && /^[A-Za-z0-9_.:-]{0,40}$/.test(v)) { out[k] = v; n++; }
    }
    return n ? out : undefined;
  }

  function push(item) {
    if (off || queue.length >= QUEUE_MAX) return;
    queue.push(item);
    if (allowed) schedule();
  }

  function schedule() {
    if (!timer) timer = setTimeout(function () { timer = null; drain(false); }, FLUSH_MS);
  }

  // Sends queued reports in batches. Nothing is sent before allow(), and nothing is sent when the URL is missing.
  function drain(keepalive) {
    if (!allowed || !BASE) return;
    while (queue.length) send(queue.splice(0, BATCH_MAX), keepalive);
  }

  function send(batch, keepalive) {
    try {
      fetch(BASE + '/collect', {
        method: 'POST', mode: 'no-cors', credentials: 'omit', keepalive: !!keepalive,
        headers: { 'content-type': 'text/plain;charset=UTF-8' },
        body: JSON.stringify({ v: 1, trace: trace, events: batch })
      }).catch(function () {});
    } catch (e) { /* a blocked or broken send is dropped */ }
  }

  // Called by the page once the age check is passed. Only then does anything leave the browser.
  function allow() {
    if (allowed || off) return;
    allowed = true;
    queue.unshift({ kind: 'event', name: 'page_view', props: { page: 'app' } });
    schedule();
  }

  function event(name, props) {
    if (NAMES.event.indexOf(name) < 0) return;
    var item = { kind: 'event', name: name }, p = clean(props);
    if (p) item.props = p;
    push(item);
  }

  function timing(name, ms, props) {
    if (NAMES.timing.indexOf(name) < 0 || typeof ms !== 'number' || !isFinite(ms) || ms < 0 || ms > 600000) return;
    var item = { kind: 'timing', name: name, value: Math.round(ms * 10) / 10 }, p = clean(props);
    if (p) item.props = p;
    push(item);
  }

  function fail(name, message, props) {
    if (NAMES.error.indexOf(name) < 0) return;
    var item = { kind: 'error', name: name, message: scrub(message) }, p = clean(props);
    if (p) item.props = p;
    push(item);
  }

  function log(level, name, props) {
    if (NAMES.log.indexOf(name) < 0 || ['info', 'warn', 'error'].indexOf(level) < 0) return;
    var item = { kind: 'log', level: level, name: name }, p = clean(props);
    if (p) item.props = p;
    push(item);
  }

  window.addEventListener('error', function (e) {
    var f = String(e.filename || '').split(/[\\/]/).pop().split('?')[0].replace(/[^A-Za-z0-9_.-]/g, '');
    fail('js_error', e.message, { where: f || 'inline', line: e.lineno || 0, col: e.colno || 0 });
  });
  window.addEventListener('unhandledrejection', function (e) {
    var r = e.reason;
    fail('js_rejection', r && r.message ? r.message : String(r));
  });
  window.addEventListener('pagehide', function () { drain(true); });

  window.signifyTelemetry = { allow: allow, event: event, timing: timing, error: fail, log: log };
})();
