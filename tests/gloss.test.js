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
const {toGloss, glossWords} = require(GLOSS_PATH);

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

// Smart punctuation from phones and keyboards: U+2018, U+2019, U+02BC and fullwidth U+FF07.
// All of them must read as the ASCII apostrophe, so "don\u2019t" is one word, not DON + T.
const APOS_VARIANTS = ['\u2018', '\u2019', '\u02BC', '\uFF07'];

test('curly apostrophes give the same gloss as straight ones', () => {
  const straight = labels(toGloss('I don\'t want', pack()));
  assert.deepEqual(straight, ['ME', 'DON\'T WANT']);
  for (const apos of APOS_VARIANTS) {
    const curly = labels(toGloss('I don' + apos + 't want', pack()));
    assert.deepEqual(curly, straight, 'U+' + apos.charCodeAt(0).toString(16).toUpperCase());
  }
});

test('glossWords reads every apostrophe variant as one ASCII apostrophe', () => {
  for (const apos of APOS_VARIANTS) {
    assert.deepEqual(glossWords('don' + apos + 't'), ['DON\'T'], JSON.stringify(apos));
    assert.deepEqual(glossWords('Don' + apos + 't stop'), ['DON\'T', 'STOP']);
  }
  assert.deepEqual(glossWords('don\'t'), ['DON\'T']);
});

test('don\'t, I\'m and can\'t stay one word with curly apostrophes', () => {
  assert.deepEqual(labels(toGloss('I\u2019m hungry', pack())), ['ME', 'HUNGRY']);
  assert.deepEqual(labels(toGloss('I\u2019m hungry', pack())), labels(toGloss('I\'m hungry', pack())));
  assert.deepEqual(labels(toGloss('I can\u2019t go', pack())), ['ME', 'CANNOT', 'GO']);
  assert.deepEqual(labels(toGloss('I can\u2019t go', pack())), labels(toGloss('I can\'t go', pack())));
  assert.deepEqual(labels(toGloss('I don\u2019t know', pack())), labels(toGloss('I don\'t know', pack())));
});

test('a possessive keeps its \'S with a curly apostrophe', () => {
  assert.deepEqual(glossWords('John\u2019s dog'), ['JOHN\'S', 'DOG']);
  assert.deepEqual(labels(toGloss('John\u2019s dog', pack())), labels(toGloss('John\'s dog', pack())));
  // A plural possessive ends in a curly apostrophe; the trailing one is dropped, as with ASCII.
  assert.deepEqual(glossWords('dogs\u2019 bowl'), ['DOGS', 'BOWL']);
});

test('words quoted in curly single quotes read as the plain word', () => {
  assert.deepEqual(glossWords('\u2018hello\u2019 there'), ['HELLO', 'THERE']);
  assert.deepEqual(labels(toGloss('She said \u2018hello\u2019 to me', pack())),
    labels(toGloss('She said \'hello\' to me', pack())));
});

test('the page tokeniser is the same function as toGloss (window.glossWords)', () => {
  const src = fs.readFileSync(GLOSS_PATH, 'utf8');
  const sandbox = {window: {}};
  vm.createContext(sandbox);
  vm.runInContext(src, sandbox, {filename: 'gloss.js'});
  assert.equal(typeof sandbox.window.glossWords, 'function');
  assert.deepEqual(Array.from(sandbox.window.glossWords('don\u2019t')), ['DON\'T']);
});
