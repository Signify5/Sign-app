// The dashboard page and its script. Both are static: they contain no data. The script gets the summary from
// /api/summary with the token the owner types in (kept in memory only, never in the URL or in storage), and it
// builds every table cell with textContent, so text stored from the site is never read as HTML.
// Neither string may contain a backtick or the sequence dollar-brace (checked by a test).

export const DASHBOARD_HTML = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex,nofollow"><title>Signify monitor</title>
<style>
body{margin:0;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:#14202B;background:#F5F7F8}
header,main{max-width:1100px;margin:0 auto;padding:16px}
h1{font-size:22px;margin:0 0 12px}
h2{font-size:17px;margin:24px 0 8px}
table{border-collapse:collapse;width:100%;background:#fff;font-size:14px}
th,td{border:1px solid #DCE2E7;padding:6px 8px;text-align:left;vertical-align:top;overflow-wrap:anywhere}
th{background:#EEF2F5}
form,.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0}
input,select,button{font:inherit;min-height:36px;padding:0 10px}
#status{color:#4E5B68;font-size:14px}
[hidden]{display:none!important}
</style></head>
<body>
<header><h1>Signify monitor</h1></header>
<main>
<form id="auth" autocomplete="off">
  <label for="token">Dashboard token</label>
  <input id="token" type="password" autocomplete="off" required>
  <button type="submit">Open</button>
</form>
<section id="app" hidden>
  <div class="bar">
    <label for="win">Window</label>
    <select id="win">
      <option value="1d">Last 24 hours</option>
      <option value="7d">Last 7 days</option>
      <option value="30d">Last 30 days</option>
    </select>
    <button id="refresh" type="button">Refresh</button>
    <span id="status" role="status"></span>
  </div>
  <h2>Counts</h2>
  <table id="counts"></table>
  <h2>Errors (grouped)</h2>
  <table id="errors"></table>
  <h2>Timings (milliseconds)</h2>
  <table id="timings"></table>
  <h2>Recent logs</h2>
  <table id="logs"></table>
</section>
</main>
<script src="dashboard.js"></script>
</body></html>
`;

export const DASHBOARD_JS = `(function () {
  'use strict';
  var token = '';
  var app = document.getElementById('app');
  var auth = document.getElementById('auth');
  var tokenBox = document.getElementById('token');
  var status = document.getElementById('status');
  var win = document.getElementById('win');

  function show(el, value) {
    el.textContent = value === null || value === undefined ? '' : String(value);
  }
  function when(ms) {
    return ms ? new Date(ms).toISOString().replace('T', ' ').slice(0, 19) : '';
  }
  function num(v) {
    return v === null || v === undefined ? '-' : String(Math.round(v * 10) / 10);
  }
  function table(el, headers, rows) {
    el.textContent = '';
    var head = document.createElement('tr');
    headers.forEach(function (h) {
      var th = document.createElement('th');
      th.textContent = h;
      head.appendChild(th);
    });
    el.appendChild(head);
    if (!rows.length) {
      var none = document.createElement('tr');
      var td = document.createElement('td');
      td.colSpan = headers.length;
      td.textContent = 'Nothing in this window.';
      none.appendChild(td);
      el.appendChild(none);
      return;
    }
    rows.forEach(function (row) {
      var tr = document.createElement('tr');
      row.forEach(function (v) {
        var cell = document.createElement('td');
        show(cell, v);
        tr.appendChild(cell);
      });
      el.appendChild(tr);
    });
  }
  function render(s) {
    table(document.getElementById('counts'), ['Item', 'Count'],
      Object.keys(s.counts).map(function (k) { return [k, s.counts[k]]; }));
    table(document.getElementById('errors'), ['Error', 'Message', 'Count', 'Last seen (UTC)'],
      s.errors.map(function (e) { return [e.name, e.message, e.count, when(e.last_seen)]; }));
    table(document.getElementById('timings'), ['Timing', 'Count', 'p50', 'p95', 'p99'],
      s.timings.map(function (t) { return [t.name, t.count, num(t.p50), num(t.p95), num(t.p99)]; }));
    table(document.getElementById('logs'), ['When (UTC)', 'Level', 'Log', 'Message', 'Details'],
      s.logs.map(function (l) {
        return [when(l.received_at), l.level, l.name, l.message, l.props ? JSON.stringify(l.props) : ''];
      }));
    show(status, 'Updated ' + when(s.generated_at) + ' UTC' +
      (s.timings_truncated ? ' (timings cut to the newest rows)' : ''));
  }
  function load() {
    show(status, 'Loading...');
    return fetch('/api/summary?window=' + encodeURIComponent(win.value), {
      headers: { authorization: 'Bearer ' + token }, cache: 'no-store', credentials: 'omit',
      referrerPolicy: 'no-referrer'
    }).then(function (res) {
      if (res.status === 401) {
        token = '';
        app.hidden = true;
        auth.hidden = false;
        show(status, 'The token was not accepted.');
        return null;
      }
      if (!res.ok) {
        show(status, 'Could not load the summary (HTTP ' + res.status + ').');
        return null;
      }
      return res.json();
    }).then(function (s) {
      if (s) {
        auth.hidden = true;
        app.hidden = false;
        render(s);
      }
    }).catch(function () {
      show(status, 'Could not reach the collector.');
    });
  }
  auth.addEventListener('submit', function (e) {
    e.preventDefault();
    token = tokenBox.value;
    tokenBox.value = '';
    load();
  });
  win.addEventListener('change', load);
  document.getElementById('refresh').addEventListener('click', load);
})();
`;
