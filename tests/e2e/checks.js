'use strict';
// The page checks. Each check waits on page state (data-state, event counters, element text),
// never on a fixed sleep. The sign file names are read from the built page (packFiles), and the checks do not
// match the wording of messages: they check that a message is shown and that it is not a raw browser error.

const { newPage } = require('./cdp');

const STRAIGHT = "I don't want";
const CURLY = 'I don\u2019t want'; // U+2019, written as an escape so this file stays ASCII

// Runs before any page script. It counts 'signed' events, the event the page fires once a sentence is signed.
const INIT = `window.__e2e = { signed: 0, last: null };
window.__csp = [];
document.addEventListener('securitypolicyviolation', e => window.__csp.push(e.violatedDirective + ' ' + e.blockedURI));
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

// Waits for the age check, then answers it the way a visitor does: types the age and presses Enter.
const passAgeGate = async (page, age = '20') => {
  await page.waitFor("!document.getElementById('gate').hidden && !document.getElementById('ageForm').hidden",
    { label: 'the age check to be shown' });
  await page.typeInto('#age', age);
  await page.pressEnter();
  await page.waitFor("document.getElementById('gate').hidden", { label: 'the age check to close after a pass' });
};

// 'locked' when the mic, the text field and the sign button are disabled and the app is inert; otherwise what was found.
const LOCK_STATE = `(() => {
  const t = document.getElementById('text').disabled, m = document.getElementById('mic').disabled,
    s = document.getElementById('say').querySelector('button').disabled, i = document.getElementById('app').inert;
  return t && m && s && i ? 'locked' : JSON.stringify({ textDisabled: t, micDisabled: m, signDisabled: s, appInert: i });
})()`;

// Only these keys may be in local storage: the two settings, and the age-check result (a pass or block flag).
const ALLOWED_KEYS = ['signify.access', 'signify.speed', 'signify-style'];
const STORAGE_CHECK = `(() => {
  const keys = Object.keys(localStorage), values = keys.map(k => localStorage.getItem(k));
  return { keys, badKeys: keys.filter(k => !${JSON.stringify(ALLOWED_KEYS)}.includes(k)),
    ageLike: values.some(v => /^\\d{1,3}$/.test(v)) };
})()`;

// Runs the full check list. Returns [{ name, ok, ms, detail }].
// opts: cdp (browser client), baseUrl, packFiles ({ core, rest } sign file names), viewport, touch, shot(name, page) (optional).
async function runSuite(opts) {
  const { cdp, baseUrl, packFiles, viewport = null, touch = false } = opts;
  const shot = async (name, page) => {
    if (opts.shot) await opts.shot(name, page);
  };
  const results = [];
  // Every page the run opens is tracked. A check closes the pages it opened when it ends (pass or fail), so a
  // page never keeps rendering into the checks that come after it.
  const live = new Set();
  const open = async o => {
    const p = await newPage(cdp, o);
    live.add(p);
    return p;
  };
  const record = async (name, fn) => {
    const start = Date.now();
    const before = new Set(live);
    let result;
    try {
      const detail = await fn();
      result = { name, ok: true, ms: Date.now() - start, detail: detail || '' };
    } catch (err) {
      result = { name, ok: false, ms: Date.now() - start, detail: err.message };
    }
    for (const p of [...live]) {
      if (!before.has(p) && p !== app) {
        await p.close();
        live.delete(p);
      }
    }
    results.push(result);
    if (opts.onResult) opts.onResult(result);
  };

  let app = null;
  const signedCount = () => app.evaluate('window.__e2e.signed');
  const wordsText = () => wordsOf(app);

  await record('reaches ready with no console errors', async () => {
    app = await open({ viewport, touch });
    await app.send('Page.addScriptToEvaluateOnNewDocument', { source: INIT });
    await app.navigate(baseUrl);
    await passAgeGate(app);
    await app.waitFor("document.getElementById('app').dataset.state === 'ready'",
      { timeout: READY_TIMEOUT, label: 'data-state to become ready' });
    await app.waitFor("!document.getElementById('text').disabled && window.__e2e.signed >= 1",
      { timeout: 60000, label: 'the first sentence to be signed' });
    if (app.errors.length) throw new Error(`console errors: ${app.errors.join(' | ')}`);
    const contact = await app.evaluate("!!document.querySelector('.credits a[href=\"mailto:vedantdaga04@gmail.com\"]')");
    if (!contact) throw new Error('the main page has no mailto link to the contact email');
    await shot('ready', app);
    return `state ready; ${app.warnings.length} console warnings (not failures): ${app.warnings.join(' | ').slice(0, 300)}; contact link shown`;
  });

  if (!app) {
    // Without the first check's page there is nothing to test below, so mark them as not run.
    for (const name of ['typing a sentence signs it', 'empty submit shows a message and signs nothing',
      'curly apostrophe signs the same as a straight one']) {
      results.push({ name, ok: false, ms: 0, detail: 'not run: the page did not reach ready' });
    }
  } else {
    await record('content security policy: present, no unsafe sources, no violations, and it blocks an injected script', async () => {
      const policy = await app.evaluate("(() => { const m = document.querySelector('meta[http-equiv=\"Content-Security-Policy\"]'); return m ? m.content : null; })()");
      if (!policy) throw new Error('the page has no Content-Security-Policy meta tag');
      if (/unsafe-|\*/.test(policy)) throw new Error(`the policy allows unsafe sources: ${policy}`);
      const before = await app.evaluate('window.__csp.length');
      if (before) throw new Error(`policy violations while loading: ${await app.evaluate('window.__csp.join(" | ")')}`);
      // Negative control: a script added at run time has no hash in the policy, so it must not run.
      await app.evaluate(`(() => { const s = document.createElement('script'); s.textContent = 'window.__cspProbe = 1';
        document.head.appendChild(s); return true; })()`);
      await app.waitFor('window.__csp.length > 0', { timeout: 5000, label: 'a violation report for the injected script' });
      if (await app.evaluate('window.__cspProbe === 1')) throw new Error('an injected inline script ran: the policy is not enforced');
      return `policy has hashes and CDN only; 0 violations while loading; injected script blocked (${await app.evaluate('window.__csp[0]')})`;
    });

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
    const page = app || await open({ viewport, touch });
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
      if (!(await page.evaluate("!!document.querySelector('meta[http-equiv=\"Content-Security-Policy\"]')"))) {
        throw new Error(`${p.file} has no Content-Security-Policy meta tag`);
      }
      const links = await page.evaluate(`[...document.querySelectorAll('a')].map(a => a.getAttribute('href'))`);
      if (!links.includes(p.other)) throw new Error(`${p.file} has no link to ${p.other}`);
      if (!links.includes('./')) throw new Error(`${p.file} has no link back to the app`);
      if (!links.includes('mailto:vedantdaga04@gmail.com')) throw new Error(`${p.file} has no mailto link to the contact email`);
      const fresh = page.errors.slice(before);
      if (fresh.length) throw new Error(`${p.file} console errors: ${fresh.join(' | ')}`);
      await shot(p.file.replace('.html', ''), page);
      seen.push(p.file);
    }
    if (!app) await page.close();
    return `loaded ${seen.join(', ')}; contact email linked on both`;
  });

  // The shared app page is not needed after this point (the checks below each open their own page).
  if (app) {
    await app.close();
    live.delete(app);
    app = null;
  }

  // A brand-new browser has not answered the age check. The privacy and terms pages must still open.
  await record('privacy and terms are readable before the age check', async () => {
    const page = await open({ viewport, touch });
    for (const p of [{ file: 'privacy.html', h1: 'Privacy' }, { file: 'terms.html', h1: 'Terms of use' }]) {
      await page.navigate(baseUrl + p.file);
      await page.waitFor("document.readyState === 'complete' && !!document.querySelector('h1')",
        { timeout: 30000, label: `${p.file} to load` });
      const h1 = await page.evaluate("document.querySelector('h1').textContent.trim()");
      if (!h1.includes(p.h1)) throw new Error(`${p.file} heading was ${JSON.stringify(h1)}`);
      if (await page.evaluate("localStorage.getItem('signify.access') !== null")) throw new Error(`${p.file} stored an age result`);
    }
    await page.close();
    return 'privacy and terms open in a new browser, before any age answer';
  });

  // Age check, before the app can be used. A visitor under 13 is blocked and the block is remembered.
  await record('age check: under 13 is blocked, the app stays locked, and the block is remembered', async () => {
    const page = await open({ viewport, touch });
    await page.send('Page.addScriptToEvaluateOnNewDocument', { source: INIT });
    await page.navigate(baseUrl);
    await page.waitFor("!document.getElementById('gate').hidden && !document.getElementById('ageForm').hidden",
      { label: 'the age question to be shown' });
    if (!(await page.evaluate("document.activeElement === document.getElementById('age')"))) {
      throw new Error('the age field does not have focus when the page opens');
    }
    // The app keeps loading behind the check. It must stay locked even once it is ready.
    await page.waitFor("document.getElementById('app').dataset.state === 'ready'",
      { timeout: READY_TIMEOUT, label: 'the app to finish loading behind the check' });
    const beforePass = await page.evaluate(LOCK_STATE);
    if (beforePass !== 'locked') throw new Error(`the app was not locked before the age check: ${beforePass}`);

    await page.typeInto('#age', '12');
    await page.pressEnter();
    await page.waitFor("!document.getElementById('gateBlock').hidden", { label: 'the not-available message' });
    const message = await page.evaluate("document.getElementById('gateBlock').textContent.trim()");
    if (!/not available/i.test(message)) throw new Error(`block message was ${JSON.stringify(message)}`);
    if (!(await page.evaluate("document.getElementById('ageForm').hidden"))) throw new Error('the age question is still shown after a block');
    if (!(await page.evaluate("document.getElementById('gate').hidden === false"))) throw new Error('the block screen is not shown');
    if ((await page.evaluate(LOCK_STATE)) !== 'locked') throw new Error('the app was unlocked after an under-13 answer');
    const stored = await page.evaluate("localStorage.getItem('signify.access')");
    if (stored !== 'blocked') throw new Error(`stored result was ${JSON.stringify(stored)}, expected "blocked"`);
    const store = await page.evaluate(STORAGE_CHECK);
    if (store.badKeys.length || store.ageLike) throw new Error(`unexpected storage: ${JSON.stringify(store)}`);
    if (page.errors.length) throw new Error(`console errors: ${page.errors.join(' | ')}`);
    await shot('age-blocked', page);

    // The block is remembered: a new visit goes straight to the message, without the age question.
    await page.navigate(baseUrl);
    await page.waitFor("!document.getElementById('gateBlock').hidden", { label: 'the block to be remembered' });
    if (!(await page.evaluate("document.getElementById('ageForm').hidden"))) throw new Error('the age question came back after a block');
    if ((await page.evaluate(LOCK_STATE)) !== 'locked') throw new Error('the app was unlocked on a return visit after a block');
    await page.close();
    return 'under 13: app locked, block shown, "blocked" stored, no age stored, block remembered on return';
  });

  await record('age check: 13 or over passes and only a pass flag is kept', async () => {
    const page = await open({ viewport, touch });
    await page.send('Page.addScriptToEvaluateOnNewDocument', { source: INIT });
    await page.navigate(baseUrl);
    await passAgeGate(page, '13');
    const stored = await page.evaluate("localStorage.getItem('signify.access')");
    if (stored !== 'pass') throw new Error(`stored result was ${JSON.stringify(stored)}, expected "pass"`);
    const store = await page.evaluate(STORAGE_CHECK);
    if (store.badKeys.length || store.ageLike) throw new Error(`unexpected storage: ${JSON.stringify(store)}`);
    await page.waitFor("document.getElementById('app').dataset.state === 'ready' && !document.getElementById('text').disabled",
      { timeout: READY_TIMEOUT, label: 'the app to be ready after a pass' });
    if (!(await page.evaluate("!document.getElementById('app').inert"))) throw new Error('the app is still inert after a pass');
    await page.typeInto('#text', 'thank you');
    await page.pressEnter();
    await page.waitFor("window.__e2e.signed >= 1", { label: 'a sentence to be signed after the pass' });
    if ((await page.evaluate('window.__e2e.last')) !== 'thank you') throw new Error('the sentence after the pass was not signed');
    if (page.errors.length) throw new Error(`console errors: ${page.errors.join(' | ')}`);

    // A return visit does not ask again.
    await page.navigate(baseUrl);
    await page.waitFor("document.getElementById('gate').hidden", { label: 'the age check to stay closed after a pass' });
    await page.waitFor("document.getElementById('app').dataset.state === 'ready' && !document.getElementById('text').disabled",
      { timeout: READY_TIMEOUT, label: 'the app to be ready on a return visit' });
    await page.close();
    return 'age 13: app opens, only "pass" stored, sentence signs, no question on a return visit';
  });

  await record('age check: a missing or impossible age is refused, and a valid one passes', async () => {
    const page = await open({ viewport, touch });
    await page.navigate(baseUrl);
    await page.waitFor("!document.getElementById('gate').hidden && !document.getElementById('ageForm').hidden",
      { label: 'the age question to be shown' });
    const labelText = await page.evaluate("(document.getElementById('age').labels[0] || {}).textContent || ''");
    if (!/age/i.test(labelText)) throw new Error(`the age field has no label: ${JSON.stringify(labelText)}`);
    for (const value of ['', '130']) {
      // Clear the message first, so the wait below sees the message from this entry and not the one before.
      await page.evaluate("document.getElementById('gateErr').textContent = ''");
      await page.typeInto('#age', value);
      await page.pressEnter();
      await page.waitFor("document.getElementById('gateErr').textContent.trim() !== ''",
        { timeout: 10000, label: `a message after the age ${JSON.stringify(value)}` });
      if (await page.evaluate("document.getElementById('gate').hidden")) throw new Error(`age ${JSON.stringify(value)} passed the check`);
      if (await page.evaluate("localStorage.getItem('signify.access')") !== null) throw new Error(`age ${JSON.stringify(value)} stored a result`);
    }
    if ((await page.evaluate("document.getElementById('age').getAttribute('aria-invalid')")) !== 'true') {
      throw new Error('the age field is not marked invalid after a refused entry');
    }
    await passAgeGate(page, '20');
    if ((await page.evaluate("localStorage.getItem('signify.access')")) !== 'pass') throw new Error('a valid age did not store the pass result');
    await page.close();
    return 'empty and out-of-range ages refused with a message; a valid age passes';
  });

  // Layout and touch targets, checked at every size the devices run uses.
  // Not listed: the skin-tone swatches (28 px, above the 24 px WCAG 2.2 minimum; five 44 px swatches would overlap
  // the Replay button at 320 px wide), and the inline text links in the notes and credits.
  await record('touch targets are at least 44 by 44 px', async () => {
    const page = await open({ viewport, touch });
    await page.navigate(baseUrl);
    await passAgeGate(page);
    await page.waitFor("document.getElementById('app').dataset.state === 'ready'",
      { timeout: READY_TIMEOUT, label: 'data-state to become ready' });
    const small = await page.evaluate(`(() => {
      const shown = e => { const cs = getComputedStyle(e), r = e.getBoundingClientRect();
        return cs.display !== 'none' && cs.visibility !== 'hidden' && r.width > 0 && r.height > 0; };
      const names = ['#mic', '#text', '#say button', '#speed', '#zoom', '#style', '#replay', '.views label', '#reload'];
      return names.flatMap(s => [...document.querySelectorAll(s)]).filter(shown)
        .map(e => ({ n: (e.id ? '#' + e.id : e.className || e.tagName) + ' ' + (e.getAttribute('aria-label') || ''),
          w: Math.round(e.getBoundingClientRect().width), h: Math.round(e.getBoundingClientRect().height) }))
        .filter(t => t.w < 44 || t.h < 44);
    })()`);
    await page.close();
    if (small.length) throw new Error(`controls smaller than 44 px: ${JSON.stringify(small)}`);
    return 'every shown control is at least 44 by 44 px';
  });

  if (viewport && viewport.width > viewport.height) {
    await record('landscape phone: the text input and mic button are on the first screen', async () => {
      const page = await open({ viewport, touch });
      await page.navigate(baseUrl);
      await passAgeGate(page);
      await page.waitFor("document.getElementById('app').dataset.state === 'ready'",
        { timeout: READY_TIMEOUT, label: 'data-state to become ready' });
      const m = await page.evaluate(`(() => ({ input: document.getElementById('text').getBoundingClientRect().bottom,
        mic: document.getElementById('mic').getBoundingClientRect().bottom, height: window.innerHeight }))()`);
      await page.close();
      if (m.input > m.height || m.mic > m.height) {
        throw new Error(`below the fold at ${viewport.width}x${viewport.height}: input bottom ${Math.round(m.input)}, mic bottom ${Math.round(m.mic)}`);
      }
      return `input bottom ${Math.round(m.input)} and mic bottom ${Math.round(m.mic)} of ${m.height} px`;
    });
  }

  // Opens a page whose requests for the named sign files fail, the way a content blocker or a dropped
  // connection would. Returns { page, blockedCount() }.
  const openBlocked = async (files) => {
    const page = await open({ viewport, touch });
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
    await passAgeGate(page);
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

  // The note under a signed sentence (its ASL order) must survive the rest of the signs arriving. The rest file is
  // held open until the note has been shown, so the download's progress messages come after it.
  await record('the note under a signed sentence stays when the rest of the signs arrive', async () => {
    const page = await open({ viewport, touch });
    let held = null;
    page.onPaused = async params => { held = params.requestId; };
    await page.send('Page.addScriptToEvaluateOnNewDocument', { source: `window.__partDone = 0;
      document.addEventListener('signpart', e => { window.__partDone = Math.max(window.__partDone, e.detail.part + 1); });` });
    await page.send('Fetch.enable', { patterns: [{ urlPattern: `*${packFiles.rest}*` }] });
    await page.navigate(baseUrl);
    await passAgeGate(page);
    await page.waitFor("document.getElementById('app').dataset.state === 'ready'",
      { timeout: READY_TIMEOUT, label: 'data-state to become ready' });
    await page.waitFor("!!document.getElementById('note') && document.getElementById('note').textContent.includes('ASL order')",
      { timeout: 60000, label: 'the note for the first sentence (core signs only) to be shown' });
    if (!held) throw new Error(`${packFiles.rest} was not requested while the check was waiting`);
    const before = await page.evaluate("document.getElementById('note').textContent");
    await page.send('Fetch.continueRequest', { requestId: held });
    await page.waitFor('window.__partDone >= 2', { timeout: 60000, label: 'the rest of the signs to load' });
    await new Promise(r => setTimeout(r, 500));
    const after = await page.evaluate("document.getElementById('note').textContent");
    if (!after.includes('ASL order')) {
      throw new Error(`the note was cleared when the signs arrived: before ${JSON.stringify(before)}, after ${JSON.stringify(after)}`);
    }
    if (/Loading the signs/.test(after)) throw new Error(`a loading message is still shown: ${JSON.stringify(after)}`);
    await page.close();
    return `note kept: ${after.slice(0, 80)}`;
  });

  // A sentence that has to wait for a sign file must not keep the note of the sentence before it, which describes
  // different words. The waiting message is shown instead, and the new sentence's note appears once it is signed.
  await record('a sentence waiting for signs does not keep the note of the sentence before it', async () => {
    const page = await open({ viewport, touch });
    let held = null;
    page.onPaused = async params => { held = params.requestId; };
    await page.send('Fetch.enable', { patterns: [{ urlPattern: `*${packFiles.rest}*` }] });
    await page.navigate(baseUrl);
    await passAgeGate(page);
    await page.waitFor("document.getElementById('app').dataset.state === 'ready'",
      { timeout: READY_TIMEOUT, label: 'data-state to become ready' });
    await page.waitFor("!!document.getElementById('note') && document.getElementById('note').textContent.includes('ASL order')",
      { timeout: 60000, label: 'the note for the first sentence (core signs only) to be shown' });
    if (!held) throw new Error(`${packFiles.rest} was not requested while the check was waiting`);
    await page.waitFor("typeof window.signText === 'function'", { timeout: 60000, label: 'window.signText' });
    await page.evaluate("window.signText('abdomen'); true");
    await page.waitFor("document.getElementById('note').textContent.includes('Your sentence will sign')",
      { timeout: 60000, label: 'the waiting message for the new sentence' });
    const waiting = await page.evaluate("document.getElementById('note').textContent");
    if (/ASL order/.test(waiting)) {
      throw new Error(`the note of the previous sentence is still shown while the new one waits: ${JSON.stringify(waiting)}`);
    }
    await page.send('Fetch.continueRequest', { requestId: held });
    await page.waitFor("document.getElementById('note').textContent.includes('ASL order: ABDOMEN')",
      { timeout: 60000, label: 'the new sentence to be signed and its note shown' });
    const after = await page.evaluate("document.getElementById('note').textContent");
    if (/Loading the signs|Your sentence will sign/.test(after)) {
      throw new Error(`a waiting message is still shown after the signs arrived: ${JSON.stringify(after)}`);
    }
    await page.close();
    return `waiting note: "${waiting.slice(0, 60)}"; after: "${after.slice(0, 40)}"`;
  });

  // Slow timers, as in a background tab. The core signs can then arrive before the player is built, and the page
  // must still set up its sign panel: ready, no console errors, the second sign file requested, and a word whose
  // sign is in that file signs.
  await record('slow background timers: sign pack arriving before the player still signs a later sign', async () => {
    const word = 'abdomen';
    const page = await open({ viewport, touch });
    await page.send('Page.addScriptToEvaluateOnNewDocument', { source: INIT_BLOCKED });
    await page.send('Page.addScriptToEvaluateOnNewDocument', { source: SLOW_TIMERS });
    await page.navigate(baseUrl);
    await passAgeGate(page);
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

// A short landscape phone (740 x 360, a small Android held sideways). The text input and mic must be on the first
// screen; before the fix the input's bottom edge was at 380 px. Runs its own page; returns [{ name, ok, ms, detail }].
async function runShortLandscape({ cdp, baseUrl }) {
  const name = 'short landscape phone (740 x 360): text input and mic are on the first screen';
  const start = Date.now();
  const page = await newPage(cdp, { viewport: { width: 740, height: 360, dpr: 2, mobile: true }, touch: true });
  try {
    await page.navigate(baseUrl);
    await passAgeGate(page);
    await page.waitFor("document.getElementById('app').dataset.state === 'ready'",
      { timeout: READY_TIMEOUT, label: 'data-state to become ready' });
    const m = await page.evaluate(`(() => ({ input: document.getElementById('text').getBoundingClientRect().bottom,
      mic: document.getElementById('mic').getBoundingClientRect().bottom, height: window.innerHeight }))()`);
    if (m.input > m.height || m.mic > m.height) {
      throw new Error(`below the fold: input bottom ${Math.round(m.input)}, mic bottom ${Math.round(m.mic)}, height ${m.height}`);
    }
    return { name, ok: true, ms: Date.now() - start, detail: `input bottom ${Math.round(m.input)} of ${m.height} px` };
  } catch (err) {
    return { name, ok: false, ms: Date.now() - start, detail: err.message };
  } finally {
    await page.close();
  }
}

module.exports = { runSuite, runShortLandscape, passAgeGate, STRAIGHT, CURLY };
