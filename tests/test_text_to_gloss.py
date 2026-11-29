"""Tests for text_to_gloss: token analysis (no model needed) and to_gloss (needs spaCy + en_core_web_sm).

Tests that need spaCy or the English model are skipped when either is missing.
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from text_to_gloss import translate  # noqa: E402  (imports nothing optional)


class _Tok:
    def __init__(self, text, idx):
        self.text = text
        self.idx = idx
        self.lemma_ = text.lower()
        self.pos_ = "X"
        self.tag_ = ""
        self.dep_ = ""


_TOKEN = re.compile(r"[A-Za-z0-9']+|[^\sA-Za-z0-9']")


def fake_nlp(text):
    """Stands in for spaCy: splits on words and punctuation, marks 'not' as a negation."""
    toks = []
    for m in _TOKEN.finditer(text):
        tok = _Tok(m.group(), m.start())
        if tok.text.lower() == "not":
            tok.dep_ = "neg"
        toks.append(tok)
    return toks


def _nlp_available():
    try:
        import text_to_gloss.gloss  # noqa: F401
        return True
    except (ImportError, OSError):
        return False


HAVE_NLP = _nlp_available()
if HAVE_NLP:
    from text_to_gloss.gloss import to_gloss  # noqa: E402


class AnalyzeTests(unittest.TestCase):
    """translate.analyze with an injected stand-in for spaCy, so these run everywhere."""

    def test_empty_and_punctuation_only_input(self):
        self.assertEqual(translate.analyze("", nlp=fake_nlp), [])
        self.assertEqual(translate.analyze("   ", nlp=fake_nlp), [])
        self.assertEqual(translate.analyze("...?!", nlp=fake_nlp), [])

    def test_words_are_uppercased_without_surrounding_punctuation(self):
        rows = translate.analyze("Hello, world!", nlp=fake_nlp)
        self.assertEqual([r["word"] for r in rows], ["HELLO", "WORLD"])

    def test_curly_apostrophes_become_ascii_before_analysis(self):
        rows = translate.analyze("I don\u2019t know", nlp=fake_nlp)
        self.assertEqual([r["word"] for r in rows], ["I", "DON'T", "KNOW"])

    # Known gap: _QUOTES in translate.py maps only U+2018, U+2019 and the backtick. gloss.js
    # reads U+02BC and U+FF07 as apostrophes too, so the two sides disagree on the words.
    @unittest.expectedFailure
    def test_modifier_letter_and_fullwidth_apostrophes_become_ascii(self):
        for apos in ("\u02bc", "\uff07"):
            rows = translate.analyze("I don" + apos + "t know", nlp=fake_nlp)
            self.assertEqual([r["word"] for r in rows], ["I", "DON'T", "KNOW"], hex(ord(apos)))

    def test_negation_flag_comes_from_the_neg_dependency(self):
        rows = translate.analyze("I do not know", nlp=fake_nlp)
        by_word = {r["word"]: r for r in rows}
        self.assertTrue(by_word["NOT"]["neg"])
        self.assertFalse(by_word["KNOW"]["neg"])

    def test_row_shape(self):
        row = translate.analyze("Dogs", nlp=fake_nlp)[0]
        self.assertEqual(set(row), {"word", "lemma", "pos", "tag", "neg"})


class TryAnalyzeTests(unittest.TestCase):
    def test_returns_none_when_the_model_is_missing_and_a_list_when_present(self):
        result = translate.try_analyze("I am hungry.")
        if HAVE_NLP:
            self.assertIsInstance(result, list)
            self.assertEqual(result[0]["word"], "I")
        else:
            self.assertIsNone(result)


@unittest.skipUnless(HAVE_NLP, "spaCy or en_core_web_sm is not installed")
class ToGlossTests(unittest.TestCase):
    def test_empty_input_gives_no_glosses(self):
        self.assertEqual(to_gloss(""), [])

    # Known defect: whitespace-only input is not treated as empty. spaCy yields a SPACE token,
    # which is not filtered, so the result is ['FS:   ']. Marked as an expected failure.
    @unittest.expectedFailure
    def test_whitespace_only_input_gives_no_glosses(self):
        self.assertEqual(to_gloss("   "), [])

    def test_unknown_names_are_fingerspelled(self):
        self.assertIn("FS:VEDANT", to_gloss("My name is Vedant."))

    def test_known_examples(self):
        # Same expectations as the self-test in text_to_gloss/gloss.py.
        cases = [
            ("I am hungry.", ["I", "HUNGRY"]),
            ("Are you hungry?", ["YOU", "HUNGRY"]),
            ("Where is the bathroom?", ["BATHROOM", "WHERE"]),
            ("What do you want?", ["YOU", "WANT", "WHAT"]),
            ("I don't understand this.", ["I", "UNDERSTAND", "THIS", "NOT"]),
            ("Did you eat my sandwich?", ["YOU", "EAT", "MY", "SANDWICH"]),
            ("My friend will not call tonight.", ["TONIGHT", "MY", "FRIEND", "CALL", "NOT"]),
            ("Who is your teacher?", ["YOUR", "TEACHER", "WHO"]),
            ("Is the store open?", ["STORE", "OPEN"]),
            ("I like coffee.", ["I", "LIKE", "COFFEE"]),
            ("Where is my grandmother going?", ["MY", "GRANDMOTHER", "GO", "WHERE"]),
            ("Does your teacher help you?", ["YOUR", "TEACHER", "HELP", "YOU"]),
        ]
        for sentence, expected in cases:
            with self.subTest(sentence=sentence):
                self.assertEqual(to_gloss(sentence), expected)


if __name__ == "__main__":
    unittest.main()
