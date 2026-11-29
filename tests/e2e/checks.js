'use strict';
// The page checks. Each check waits on page state (data-state, event counters, element text),
// never on a fixed sleep. The sign file names are read from the built page (packFiles), and the checks do not
// match the wording of messages: they check that a message is shown and that it is not a raw browser error.

const { newPage } = require('./cdp');

const STRAIGHT = "I don't want";
const CURLY = 'I don\u2019t want'; // U+2019, written as an escape so this file stays ASCII

// Runs before any page script. It counts 'signed' events, the event the page fires once a sentence is signed.
const INIT = `window.__e2e = { signed: 0, last: null };
document.addEventListener('signed', e => { window.__e2e.signed += 1; window.__e2e.last = e.detail && e.detail.text; });`;

// Same counters for the blocked-file pages, plus what the page reports when a sign file fails and what each
// signed sentence contained (fingerspelled words are result.spelled).
const INIT_BLOCKED = `window.__e2e = { signed: 0, last: null, details: [], signsError: null };
document.addEventListener('signed', e => { const d = e.detail || {}, r = d.result || {};
  window.__e2e.signed += 1; window.__e2e.last = d.text;
  window.__e2e.details.push({ text: d.text, signs: (r.items || []).length, spelled: r.spelled || [] }); });
document.addEventListener('signserror', e => { window.__e2e.signsError = { fatal: !!(e.detail && e.detail.fatal), message: e.detail && e.detail.message }; });`;

// Runs before any page script. A background tab runs requestAnimationFrame rarely and delays short timers, so the
// player's start-up steps (which wait on both) take much longer than the sign download. This makes them take 1 s.
const SLOW_TIMERS = `(() => {
  const realTimeout = window.setTimeout.bind(window);
  window.setTimeout = (fn, ms, ...args) => realTimeout(fn, (Number(ms) || 0) < 100 ? 1000 : ms, ...args);
  window.requestAnimationFrame = cb => realTimeout(() => cb(performance.now()), 1000);
})();`;

const READY_TIMEOUT = 120000;

// One entry per sign shown in the ASL line, joined with spaces so the text reads as words.
const wordsOf = page => page.evaluate(
  "[...document.getElementById('words').children].map(s => s.textContent.trim()).filter(Boolean).join(' ')");

// Runs the full check list. Returns [{ name, ok, ms, detail }].
// opts: cdp (browser client), baseUrl, packFiles ({ core, rest } sign file names), viewport, touch, shot(name, page) (optional).
async function runSuite(opts) {
  const { cdp, baseUrl, packFiles, viewport = null, touch = false } = opts;
  const shot = async (name, page) => {
    if (opts.shot) await opts.shot(name, page);
  };
  const results = [];
  const record = async (name, fn) => {
    const start = Date.now();
    try {
      const detail = await fn();
      results.push({ name, ok: true, ms: Date.now() - start, detail: detail || '' });
    } catch (err) {
      results.push({ name, ok: false, ms: Date.now() - start, detail: err.message });
    }
  };

  let app = null;
  const signedCount = () => app.evaluate('window.__e2e.signed');
  const wordsText = () => wordsOf(app);

  await record('reaches ready with no console errors', async () => {
    app = await newPage(cdp, { viewport, touch });
    await app.send('Page.addScriptToEvaluateOnNewDocument', { source: INIT });
    await app.navigate(baseUrl);
    await app.waitFor("document.getElementById('app').dataset.state === 'ready'",
      { timeout: READY_TIMEOUT, label: 'data-state to become ready' });
    await app.waitFor("!document.getElementById('text').disabled && window.__e2e.signed >= 1",
      { timeout: 60000, label: 'the first sentence to be signed' });
    if (app.errors.length) throw new Error(`console errors: ${app.errors.join(' | ')}`);
    await shot('ready', app);
    return `state ready; ${app.warnings.length} console warnings (not failures)`;
  });

  if (!app) {
    // Without the first check's page there is nothing to test below, so mark them as not run.
    for (const name of ['typing a sentence signs it', 'empty submit shows a message and signs nothing',
      'curly apostrophe signs the same as a straight one']) {
      results.push({ name, ok: false, ms: 0, detail: 'not run: the page did not reach ready' });
    }
  } else {
    await record('typing a sentence signs it', async () => {
      const before = await signedCount();
      await app.typeInto('#text', 'thank you');
      await app.pressEnter();
      await app.waitFor(`window.__e2e.signed > ${before}`, { label: 'a new signed event' });
      const last = await app.evaluate('window.__e2e.last');
      if (last !== 'thank you') throw new Error(`signed text was ${JSON.stringify(last)}`);
      const words = await wordsText();
      if (!words) throw new Error('no ASL words were shown');
      await app.waitFor("window.player && window.player.tl && window.player.tl.segments.length > 0 && window.player.t > 0",
        { label: 'the signer timeline to start playing' });
      await shot('signed', app);
      return `ASL words: ${words}`;
    });

    await record('empty submit shows a message and signs nothing', async () => {
      for (const value of ['', '   ']) {
        const count = await signedCount();
        const words = await wordsText();
        // Clear the status text first, so the wait below sees the message from this submit and not an old one.
        await app.evaluate("document.getElementById('status').textContent = ''");
        await app.typeInto('#text', value);
        await app.pressEnter();
        await app.waitFor("document.getElementById('status').textContent.trim() !== ''",
          { timeout: 10000, label: 'a message after an empty submit' });
        const after = await signedCount();
        if (after !== count) throw new Error(`empty submit signed a sentence (${JSON.stringify(value)})`);
        if ((await wordsText()) !== words) throw new Error(`ASL words changed after empty submit (${JSON.stringify(value)})`);
      }
      await shot('empty-submit', app);
      return 'message shown for empty and whitespace-only input; no sentence signed';
    });

    await record('curly apostrophe signs the same as a straight one', async () => {
      let count = await signedCount();
      await app.typeInto('#text', STRAIGHT);
      await app.pressEnter();
      await app.waitFor(`window.__e2e.signed > ${count} && window.__e2e.last === ${JSON.stringify(STRAIGHT)}`,
        { label: 'the straight-apostrophe sentence to be signed' });
      const straight = await wordsText();

      count = await signedCount();
      await app.typeInto('#text', CURLY);
      await app.pressEnter();
      await app.waitFor(`window.__e2e.signed > ${count} && window.__e2e.last === ${JSON.stringify(CURLY)}`,
        { label: 'the curly-apostrophe sentence to be signed' });
      const curly = await wordsText();
      const english = await app.evaluate("document.getElementById('eng').textContent.trim()");

      if (!straight) throw new Error('no ASL words for the straight-apostrophe sentence');
      if (curly !== straight) throw new Error(`words differ: straight ${JSON.stringify(straight)} vs curly ${JSON.stringify(curly)}`);
      if (english.toLowerCase() !== CURLY.toLowerCase()) throw new Error(`English line was ${JSON.stringify(english)}`);
      return `same ASL words: ${curly}`;
    });
  }

  // Legal pages are plain HTML and need no WebGL, so they run in the same page after the app checks.
  await record('privacy and terms pages load and link to each other', async () => {
    const page = app || await newPage(cdp, { viewport, touch });
    const pages = [
      { file: 'privacy.html', h1: 'Privacy', other: 'terms.html' },
      { file: 'terms.html', h1: 'Terms of use', other: 'privacy.html' },
    ];
    const seen = [];
    for (const p of pages) {
      const before = page.errors.length;
      await page.navigate(baseUrl + p.file);
      await page.waitFor("document.readyState === 'complete' && !!document.querySelector('h1')",
        { timeout: 30000, label: `${p.file} to load` });
      const h1 = await page.evaluate("document.querySelector('h1').textContent.trim()");
      if (!h1.includes(p.h1)) throw new Error(`${p.file} heading was ${JSON.stringify(h1)}`);
      const links = await page.evaluate(`[...document.querySelectorAll('a')].map(a => a.getAttribute('href'))`);
      if (!links.includes(p.other)) throw new Error(`${p.file} has no link to ${p.other}`);
      if (!links.includes('./')) throw new Error(`${p.file} has no link back to the app`);
      const fresh = page.errors.slice(before);
      if (fresh.length) throw new Error(`${p.file} console errors: ${fresh.join(' | ')}`);
      await shot(p.file.replace('.html', ''), page);
      seen.push(p.file);
    }
    if (!app) await page.close();
    return `loaded ${seen.join(', ')}`;
  });

  // Opens a page whose requests for the named sign files fail, the way a content blocker or a dropped
  // connection would. Returns { page, blockedCount() }.
  const openBlocked = async (files) => {
    const page = await newPage(cdp, { viewport, touch });
    let blocked = 0;
    page.onPaused = async params => {
      const file = new URL(params.request.url).pathname.split('/').pop();
      if (files.includes(file)) {
        blocked += 1;
        await page.send('Fetch.failRequest', { requestId: params.requestId, errorReason: 'BlockedByClient' });
      } else {
        await page.send('Fetch.continueRequest', { requestId: params.requestId });
      }
    };
    await page.send('Page.addScriptToEvaluateOnNewDocument', { source: INIT_BLOCKED });
    await page.send('Fetch.enable', { patterns: files.map(f => ({ urlPattern: `*${f}*` })) });
    await page.navigate(baseUrl);
    return { page, blockedCount: () => blocked };
  };

  await record('blocked signs-core file shows an error', async () => {
    const { page, blockedCount } = await openBlocked([packFiles.core]);
    await page.waitFor("document.getElementById('app').dataset.state === 'error'",
      { timeout: READY_TIMEOUT, label: 'data-state to become error' });
    if (blockedCount() < 1) throw new Error(`the core sign file was never requested, so nothing was blocked (${packFiles.core})`);
    if (!(await page.evaluate("!document.getElementById('reload').hidden"))) throw new Error('error state has no visible reload button');
    if (!(await page.evaluate("document.getElementById('text').disabled"))) throw new Error('the text field is still enabled in the error state');
    const shown = await page.evaluate("document.getElementById('msg').textContent.trim() + ' | ' + document.getElementById('status').textContent.trim()");
    if (!shown.split(' | ')[0]) throw new Error('the error state shows no message');
    if (/failed to fetch|typeerror|networkerror/i.test(shown)) throw new Error(`the error state shows a raw browser error: ${JSON.stringify(shown)}`);
    if (!page.errors.some(e => /failed to fetch|err_blocked|blocked/i.test(e))) {
      throw new Error('the technical detail of the failure was not logged to the console');
    }
    await shot('blocked', page);
    await page.close();
    return `blocked ${blockedCount()} request(s) for ${packFiles.core}; error state shown`;
  });

  await record('blocked signs file: a core sentence still signs, a later sign is not fingerspelled, user is told', async () => {
    const { page, blockedCount } = await openBlocked([packFiles.rest]);
    await page.waitFor("document.getElementById('app').dataset.state === 'ready'",
      { timeout: READY_TIMEOUT, label: 'data-state to become ready' });
    await page.waitFor("window.__e2e.signsError !== null",
      { timeout: 60000, label: 'the page to report that the second sign file failed' });
    if (blockedCount() < 1) throw new Error(`the second sign file was never requested, so nothing was blocked (${packFiles.rest})`);
    const info = await page.evaluate("window.__e2e.signsError");
    if (info.fatal) throw new Error('losing the second sign file was treated as fatal');
    if (await page.evaluate("document.getElementById('app').dataset.state") !== 'ready') {
      throw new Error('the page left the ready state when only the second sign file failed');
    }
    await page.waitFor("!document.getElementById('text').disabled && window.__e2e.signed >= 1",
      { timeout: 60000, label: 'the first sentence to be signed' });

    // A sentence made only of core signs still signs.
    let count = await page.evaluate('window.__e2e.signed');
    await page.typeInto('#text', 'thank you');
    await page.pressEnter();
    await page.waitFor(`window.__e2e.signed > ${count}`, { label: 'the core sentence to be signed' });
    let last = await page.evaluate('window.__e2e.details[window.__e2e.details.length - 1]');
    if (last.text !== 'thank you') throw new Error(`signed text was ${JSON.stringify(last.text)}`);
    if (last.signs < 1 || last.spelled.length) throw new Error(`core sentence was not plainly signed: ${JSON.stringify(last)}`);
    if (!(await wordsOf(page))) throw new Error('no ASL words were shown for the core sentence');

    // A word whose sign is in the second file: found from the page's own sign table and tokeniser.
    const later = await page.evaluate(`(() => {
      const core = LIB.parts[0].rows;
      for (const g of Object.keys(LIB.signs)) {
        if (LIB.signs[g][0] < core) continue;
        const w = g.toLowerCase();
        const r = toGloss(w, LIB, null);
        if (r.items.length === 1 && r.items[0].gloss === g && !r.items[0].spell && !r.spelled.length) return w;
      }
      return null;
    })()`);
    if (!later) throw new Error('could not find a word whose sign is only in the second sign file');
    const wordsBefore = await wordsOf(page);
    count = await page.evaluate('window.__e2e.signed');
    // Clear the status first, so the wait below sees the message from this submit and not an old one.
    await page.evaluate("document.getElementById('status').textContent = ''");
    await page.typeInto('#text', later);
    await page.pressEnter();
    // The page must say, on screen, that the sentence was not signed. It must not keep saying the signs are loading,
    // and it must not show the browser's raw error. (Wording is not checked.)
    await page.waitFor("document.getElementById('status').textContent.trim() !== ''",
      { timeout: 20000, label: 'a message on screen after typing a word whose sign is missing' });
    const told = await page.evaluate("document.getElementById('status').textContent.trim()");
    if (/\d+\s*%|when they are ready|failed to fetch/i.test(told)) {
      throw new Error(`the message is a progress or raw error text, not a notice that the sign is missing: ${JSON.stringify(told)}`);
    }
    if (!(await page.evaluate("(() => { const r = document.getElementById('status').getBoundingClientRect(); return r.width > 0 && r.height > 0; })()"))) {
      throw new Error('the message is not visible');
    }
    // A wrong fingerspelling would come as a signed event within this time; give it a moment to show up.
    await new Promise(r => setTimeout(r, 1500));
    const events = (await page.evaluate('window.__e2e.details')).slice(count);
    const spelled = events.filter(d => d.spelled.length);
    if (spelled.length) throw new Error(`the later sign was fingerspelled: ${JSON.stringify(spelled)}`);
    if (events.some(d => d.signs > 0)) throw new Error(`a sentence needing the missing sign was signed: ${JSON.stringify(events)}`);
    const words = await wordsOf(page);
    if (/(^|\s)fs-/i.test(words)) throw new Error(`fingerspelling shown for the later sign: ${words}`);
    if (words !== wordsBefore) throw new Error(`the ASL words changed for a sentence that was not signed: ${JSON.stringify(words)}`);
    // The player still works afterwards: a core sentence signs again.
    count = await page.evaluate('window.__e2e.signed');
    await page.typeInto('#text', 'thank you');
    await page.pressEnter();
    await page.waitFor(`window.__e2e.details.slice(${count}).some(d => d.text === 'thank you' && d.signs > 0)`,
      { label: 'the core sentence to sign again after the notice' });
    await shot('blocked-rest', page);
    await page.close();
    return `core sentence signed; "${later}" not signed or fingerspelled; user told: ${JSON.stringify(told)}`;
  });

  // Slow timers, as in a background tab. The core signs can then arrive before the player is built, and the page
  // must still set up its sign panel: ready, no console errors, the second sign file requested, and a word whose
  // sign is in that file signs.
  await record('slow background timers: sign pack arriving before the player still signs a later sign', async () => {
    const word = 'abdomen';
    const page = await newPage(cdp, { viewport, touch });
    await page.send('Page.addScriptToEvaluateOnNewDocument', { source: INIT_BLOCKED });
    await page.send('Page.addScriptToEvaluateOnNewDocument', { source: SLOW_TIMERS });
    await page.navigate(baseUrl);
    await page.waitFor("document.getElementById('app').dataset.state === 'ready'",
      { timeout: READY_TIMEOUT, label: 'data-state to become ready' });
    await page.waitFor("window.__e2e.signed >= 1 || window.__e2e.signsError !== null",
      { timeout: 60000, label: 'the first sentence to be signed, or a sign-file error' });
    if (page.errors.length) throw new Error(`console errors: ${page.errors.join(' | ')}`);
    const info = await page.evaluate('window.__e2e.signsError');
    if (info) throw new Error(`the page reported a sign-file error: ${JSON.stringify(info)}`);
    const requested = await page.evaluate(
      `performance.getEntriesByType('resource').some(e => e.name.includes(${JSON.stringify(packFiles.rest)}))`);
    if (!requested) throw new Error(`${packFiles.rest} was never requested`);
    const needsRest = await page.evaluate(`(() => {
      const r = toGloss(${JSON.stringify(word)}, LIB, null);
      return r.items.length === 1 && !r.items[0].spell && LIB.signs[r.items[0].gloss][0] >= LIB.parts[0].rows;
    })()`);
    if (!needsRest) throw new Error(`"${word}" has no sign in the second sign file, so this check does not test it`);

    const count = await page.evaluate('window.__e2e.signed');
    await page.typeInto('#text', word);
    await page.pressEnter();
    await page.waitFor(`window.__e2e.signed > ${count}`, { timeout: 60000, label: `"${word}" to be signed` });
    const last = await page.evaluate('window.__e2e.details[window.__e2e.details.length - 1]');
    if (last.text !== word) throw new Error(`signed text was ${JSON.stringify(last.text)}`);
    if (last.signs < 1 || last.spelled.length) throw new Error(`"${word}" was not signed plainly: ${JSON.stringify(last)}`);
    if (page.errors.length) throw new Error(`console errors: ${page.errors.join(' | ')}`);
    await shot('slow-timers', page);
    await page.close();
    return `ready; no console errors; ${packFiles.rest} requested; "${word}" signed with ${last.signs} sign(s)`;
  });

  if (app) await app.close();
  return results;
}

module.exports = { runSuite, STRAIGHT, CURLY };
