"""Gloss names and clip ids from upstream data never leave their folder (L1). No network is used."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from gloss_to_asl.clips import SAFE_GLOSS, SAFE_ID, child_path, is_safe_name  # noqa: E402


def _module_available(name):
    try:
        __import__(name)
        return True
    except ImportError:
        return False


class SafeNames(unittest.TestCase):

    def test_real_gloss_forms_are_accepted(self):
        for gloss in ("book", "CAN'T", "t-shirt", "mother in law", "ALL OF A SUDDEN", "1"):
            self.assertTrue(is_safe_name(gloss, SAFE_GLOSS), gloss)

    def test_path_tricks_are_refused(self):
        for gloss in ("../evil", "../../evil", "a/b", "a\\b", "..", ".", "a.b", "", "c:x", "x\n", "ok;rm"):
            self.assertFalse(is_safe_name(gloss, SAFE_GLOSS), repr(gloss))

    def test_ids_are_digits_or_simple_tokens(self):
        self.assertTrue(is_safe_name("60457", SAFE_ID))
        self.assertTrue(is_safe_name("signbank-CVE_12", SAFE_ID))
        for value in ("../x", "1/2", "1 2", "", None, 12):
            self.assertFalse(is_safe_name(value, SAFE_ID), repr(value))


class ChildPath(unittest.TestCase):

    def test_a_normal_child_stays_inside(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "wlasl"
            self.assertEqual(child_path(base, "book", "60457.mp4"), base / "book" / "60457.mp4")

    def test_parts_that_could_leave_the_folder_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "wlasl"
            for parts in (("..", "x.mp4"), ("book", ".."), ("a/b", "x.mp4"), ("a\\b", "x.mp4"), ("", "x.mp4")):
                with self.assertRaises(ValueError, msg=str(parts)):
                    child_path(base, *parts)


@unittest.skipUnless(_module_available("requests") and _module_available("cv2"),
                     "requests and OpenCV are needed to import setup_clips (not installed in CI)")
class SelectCandidates(unittest.TestCase):

    def test_unsafe_gloss_and_id_never_become_a_video_path(self):
        from gloss_to_asl import setup_clips

        wlasl = [
            {"gloss": "../../evil", "instances": [
                {"video_id": 1, "url": "https://host.example/evil.mp4", "fps": 25}]},
            {"gloss": "book", "instances": [
                {"video_id": "../x", "url": "https://host.example/bad.mp4", "fps": 25}]},
            {"gloss": "book", "instances": [
                {"video_id": 123, "url": "https://host.example/good.mp4", "fps": 25}]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "wlasl"
            per_gloss, skipped = setup_clips.select_candidates(wlasl, None, base)
            self.assertEqual(len(per_gloss), 1)
            video = Path(per_gloss[0][0]["video"])
            self.assertTrue(video.resolve().is_relative_to(base.resolve()), video)
            self.assertEqual(video, base / "book" / "123.mp4")
            reasons = sorted(s["reason"] for s in skipped)
            self.assertEqual(reasons, ["unsafe gloss name", "unsafe video id"])


if __name__ == "__main__":
    unittest.main()
