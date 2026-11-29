"""The website splits the sign pack into a core part (loaded first) and the rest.

Checks that the split only moves rows around: every sign decodes to the same numbers as before.
Needs only numpy (the same as CI).
"""
from __future__ import annotations

import base64
import gzip
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from gloss_to_asl.library import (CORE_PART, PACK_PATH, PRESETS, REST_PART, SPELLED, core_glosses,  # noqa: E402
                                  load_pack, preset_match, split_pack)


def _arrays(raw: bytes, layout, bw: int):
    out = {}
    for name, dtype, off, size in layout:
        cols = 7 if name == "head" else bw
        out[name] = np.frombuffer(raw, dtype=np.dtype(dtype), count=size, offset=off).reshape(-1, cols)
    return out


class SplitPackTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.lib = load_pack(PACK_PATH)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)
        cls.core = core_glosses(cls.lib["signs"])
        cls.split = split_pack(cls.lib, cls.core, cls.folder)
        cls.bw = (cls.lib["nBones"] - 1) * 3
        cls.orig = _arrays(gzip.decompress(base64.b64decode(cls.lib["blob"])), cls.lib["layout"], cls.bw)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_two_parts_with_matching_files(self):
        parts = self.split["parts"]
        self.assertEqual([p["url"].split("?")[0] for p in parts], [CORE_PART, REST_PART])
        for name, part in zip([CORE_PART, REST_PART], parts):
            data = (self.folder / name).read_bytes()
            self.assertEqual(len(data), part["size"], name)
            self.assertGreater(len(data), 0, name)
        self.assertNotIn("blob", self.split)
        self.assertNotIn("layout", self.split)

    def test_core_rows_come_first_and_cover_every_sign(self):
        parts = self.split["parts"]
        core_rows = parts[0]["rows"]
        self.assertEqual(core_rows + parts[1]["rows"], self.orig["head"].shape[0])
        for gloss, (k, n, mask) in self.split["signs"].items():
            rows = n * bin(mask).count("1")
            if gloss in self.core:
                self.assertLessEqual(k + rows, core_rows, gloss)
            else:
                self.assertGreaterEqual(k, core_rows, gloss)
                self.assertLessEqual(k + rows, core_rows + parts[1]["rows"], gloss)

    def test_every_sign_decodes_to_the_same_rows(self):
        new = {}
        for name, part in zip([CORE_PART, REST_PART], self.split["parts"]):
            new[name] = _arrays(gzip.decompress((self.folder / name).read_bytes()), part["layout"], self.bw)
        core_rows = self.split["parts"][0]["rows"]
        for gloss, (old_k, n, mask) in self.lib["signs"].items():
            new_k, n2, mask2 = self.split["signs"][gloss]
            self.assertEqual((n, mask), (n2, mask2), gloss)
            rows = n * bin(mask).count("1")
            if new_k < core_rows:
                src = new[CORE_PART]
                start = new_k
            else:
                src = new[REST_PART]
                start = new_k - core_rows
            for key in ("head", "bones"):
                a = self.orig[key][old_k:old_k + rows]
                b = src[key][start:start + rows]
                np.testing.assert_array_equal(a, b, err_msg=f"{gloss} {key}")

    def test_split_is_deterministic(self):
        again = split_pack(self.lib, self.core, Path(tempfile.mkdtemp()))
        self.assertEqual(again["parts"], self.split["parts"])
        self.assertEqual(again["signs"], self.split["signs"])

    def test_presets_only_need_core_signs(self):
        core = set(self.core)
        for phrase in PRESETS:
            missing = [w for w in preset_match(phrase, core)[1] if w not in SPELLED]
            self.assertEqual(missing, [], f"{phrase!r} needs a sign that is not in the core part")

    def test_core_is_small(self):
        # The point of the split: the first part is a small fraction of the sign rows.
        total = self.split["parts"][0]["rows"] + self.split["parts"][1]["rows"]
        self.assertLess(self.split["parts"][0]["rows"] / total, 0.10)


if __name__ == "__main__":
    unittest.main()
