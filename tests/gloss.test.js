'use strict';
// Tests for gloss_to_asl/assets/hand/gloss.js (the English -> ASL gloss used by the website).
// Run: node --test tests/gloss.test.js

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const zlib = require('node:zlib');

const GLOSS_PATH = path.join(__dirname, '..', 'gloss_to_asl', 'assets', 'hand', 'gloss.js');
const PACK_PATH = path.join(__dirname, '..', 'gloss_to_asl', 'assets', 'signs.json.gz');
const {toGloss} = require(GLOSS_PATH);

// Small lexicon for unit tests. Sign values only need to be truthy.
const S = {};
['HELLO', 'ME', 'YOU', 'NAME', 'MY', 'WHAT', 'WHERE', 'BATHROOM', 'THANK YOU', 'WANT', 'DON\'T WANT',
  'THREE', 'CAT', 'HAVE', 'WILL', 'GO', 'STORE', 'NOW', 'TODAY', 'TOMORROW', 'NOT'].forEach(g => { S[g] = {}; });
const SMALL = {signs: S, alias: {}, tags: {}, nouns: [], drop: ['IS', 'A', 'THE']};

// The shipped lexicon (same file the site bakes in), read as the site does.
let PACK = null;
function pack() {
  if (!PACK) {
    const raw = zlib.gunzipSync(fs.readFileSync(PACK_PATH)).toString('utf8');
    const p = JSON.parse(raw);
    PACK = {signs: p.signs, alias: p.alias || {}, tags: p.tags || {}, nouns: p.nouns || [], drop: p.drop || []};
  }
  return PACK;
}

// Compact view of the output for readable assertions. Array.from keeps the result in this
// realm, so deepStrictEqual also works for output produced inside a vm context.
const labels = out => Array.from(out.items, x => (x.spell ? 'FS-' + x.spell : x.gloss));

test('empty and whitespace-only input give no items', () => {
  for (const text of ['', '   ', '\n\t', '...', '?!']) {
    const out = toGloss(text, SMALL);
    assert.deepEqual(out.items, [], JSON.stringify(text));
    assert.deepEqual(out.spelled, [], JSON.stringify(text));
  }
});

test('result has the documented shape', () => {
  const out = toGloss('Hello', SMALL);
  for (const key of ['items', 'spelled', 'dropped', 'swapped', 'added']) {
    assert.ok(Array.isArray(out[key]), key);
  }
  assert.deepEqual(labels(out), ['HELLO']);
});

test('known words map to their signs and drop filler words', () => {
  assert.deepEqual(labels(toGloss('My name is Vedant', SMALL)).slice(0, 2), ['MY', 'NAME']);
  assert.deepEqual(labels(toGloss('Thank you', SMALL)), ['THANK YOU']);
});

test('unknown words are fingerspelled and recorded in spelled', () => {
  const out = toGloss('Hello Zorblax', SMALL);
  assert.deepEqual(labels(out), ['HELLO', 'FS-ZORBLAX']);
  assert.deepEqual(out.spelled, ['ZORBLAX']);
});

test('names are fingerspelled with the shipped lexicon', () => {
  const out = toGloss('My name is Vedant.', pack());
  assert.deepEqual(labels(out), ['MY', 'NAME', 'FS-VEDANT']);
  assert.deepEqual(out.spelled, ['VEDANT']);
});

test('numbers 0-10 use their number sign; longer numbers are signed digit by digit', () => {
  assert.deepEqual(labels(toGloss('7', pack())), ['SEVEN']);
  assert.deepEqual(labels(toGloss('I have 3 cats', pack())), ['ME', 'HAVE', 'THREE', 'CAT']);
  // 10 is the last number with its own sign (digit-by-digit would give ONE ZERO).
  assert.deepEqual(labels(toGloss('10 dogs', pack())), ['TEN', 'DOG']);
  // Known behaviour: 11 and 12 are not single signs; each digit is signed in turn.
  assert.deepEqual(labels(toGloss('11 dogs', pack())), ['ONE', 'ONE', 'DOG']);
  assert.deepEqual(labels(toGloss('12 apples', pack())), ['ONE', 'TWO', 'APPLE']);
});

test('questions put the wh-word last and mark the clause', () => {
  const out = toGloss('Where is the bathroom?', pack());
  assert.deepEqual(labels(out), ['BATHROOM', 'WHERE']);
  assert.ok(out.items.every(x => x.mark === 'wh'), JSON.stringify(out.items));
});

test('contraction phrases stay together (I DON\'T WANT)', () => {
  assert.deepEqual(labels(toGloss('I don\'t want', pack())), ['ME', 'DON\'T WANT']);
});

test('output labels contain only A-Z, 0-9, apostrophe and space (no markup)', () => {
  const hostile = '<img src=x onerror=alert(1)> & "Jerry" <script>x</script> 99 Zorblax!';
  const out = toGloss(hostile, pack());
  for (const item of out.items) {
    const label = item.spell || item.gloss;
    assert.match(label, /^[A-Z0-9' ]+$/, JSON.stringify(item));
  }
});

test('calling toGloss does not change the lexicon and is repeatable', () => {
  const lex = pack();
  const before = JSON.stringify(lex);
  const first = JSON.stringify(toGloss('I am hungry. Where is the store?', lex));
  const second = JSON.stringify(toGloss('I am hungry. Where is the store?', lex));
  assert.equal(first, second);
  assert.equal(JSON.stringify(lex), before);
});

test('loads in a browser-like global without module, and exposes toGloss on window', () => {
  const src = fs.readFileSync(GLOSS_PATH, 'utf8');
  const sandbox = {window: {}};
  vm.createContext(sandbox);
  vm.runInContext(src, sandbox, {filename: 'gloss.js'});
  assert.equal(typeof sandbox.window.toGloss, 'function');
  assert.deepEqual(labels(sandbox.window.toGloss('Hello', SMALL)), ['HELLO']);
});

test('a backtick is read as an apostrophe', () => {
  assert.deepEqual(labels(toGloss('I don`t want', pack())), labels(toGloss('I don\'t want', pack())));
});

// Known defect: curly apostrophes (U+2018 / U+2019) are not normalised in words(),
// so "don\u2019t" splits into DON and T and is fingerspelled. Python's translate.py
// and the page's norm() both treat them as apostrophes. Marked as TODO (expected failure).
test('curly apostrophes give the same gloss as straight ones', {
  todo: 'known bug: gloss.js words() maps only ASCII apostrophes (see the regex in words())',
}, () => {
  const straight = labels(toGloss('I don\'t want', pack()));
  const curly = labels(toGloss('I don\u2019t want', pack()));
  assert.deepEqual(curly, straight);
});
