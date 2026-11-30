"""Tests for speech_to_text pure logic: postprocess, engine base classes, VAD, and the session
state machine (driven with fake engine and VAD, no microphone).

Skips cleanly: the session tests need sounddevice (imported by audio.py), the Silero test needs
torch and silero-vad to be absent to make sense.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from speech_to_text.engine import EngineAdapter, EngineLoadError, VoskAdapter  # noqa: E402
from speech_to_text.postprocess import normalize  # noqa: E402
from speech_to_text.vad import SileroVAD, VoiceActivityDetector  # noqa: E402


def _module_available(name):
    try:
        __import__(name)
        return True
    except ImportError:
        return False


HAVE_SESSION_DEPS = _module_available("sounddevice")
if HAVE_SESSION_DEPS:
    from speech_to_text.session import SignifySession  # noqa: E402


class NormalizeTests(unittest.TestCase):
    def test_empty_and_blank_input(self):
        self.assertEqual(normalize(""), "")
        self.assertEqual(normalize("   \n\t "), "")

    def test_collapses_whitespace_capitalises_and_adds_full_stop(self):
        self.assertEqual(normalize("  hello    there  "), "Hello there.")

    def test_keeps_existing_sentence_end(self):
        self.assertEqual(normalize("what time is it?"), "What time is it?")
        self.assertEqual(normalize("stop!"), "Stop!")
        self.assertEqual(normalize("already done."), "Already done.")

    def test_markup_is_not_interpreted(self):
        # Text is plain; the page escapes it. normalize must not drop or change the characters.
        self.assertEqual(normalize("<b>hi</b>"), "<b>hi</b>.")


class EngineTests(unittest.TestCase):
    def test_base_adapter_methods_are_not_implemented(self):
        base = EngineAdapter()
        with self.assertRaises(NotImplementedError):
            base.load("small")
        with self.assertRaises(NotImplementedError):
            base.feed(np.zeros(10, dtype=np.float32), 16000)
        with self.assertRaises(NotImplementedError):
            base.flush(True)
        with self.assertRaises(NotImplementedError):
            base.reset()

    def test_vosk_without_a_loaded_model_is_inert(self):
        adapter = VoskAdapter()
        adapter.feed(np.zeros(10, dtype=np.float32), 16000)
        self.assertIsNone(adapter.flush(False))
        self.assertIsNone(adapter.flush(True))
        adapter.reset()
        adapter.close()

    def test_vosk_load_fails_with_a_clear_error_when_model_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = VoskAdapter(model_dir=str(Path(tmp) / "no-such-model"))
            # Fails either because vosk is not installed or because the model folder is missing.
            with self.assertRaises(EngineLoadError):
                adapter.load("no-such-model-size")


class SileroVADTests(unittest.TestCase):
    def test_default_threshold(self):
        self.assertEqual(SileroVAD().threshold, 0.5)

    def test_base_detector_is_abstract(self):
        with self.assertRaises(NotImplementedError):
            VoiceActivityDetector().is_speech(np.zeros(4, dtype=np.float32), 16000)

    @unittest.skipIf(_module_available("torch") and _module_available("silero_vad"),
                     "torch and silero-vad are installed; the missing-package path is not reachable")
    def test_missing_torch_or_silero_raises_runtime_error(self):
        with self.assertRaises(RuntimeError):
            SileroVAD()._ensure_loaded()


class _FakeEngine:
    """Engine stand-in: partial text is always 'partial words'; final text is set by the test."""

    def __init__(self, final_text="hello there"):
        self.final_text = final_text
        self.feeds = 0
        self.flushes = []
        self.resets = 0

    def load(self, model_size, device=None):
        pass

    def warm_up(self):
        pass

    def feed(self, chunk, sample_rate):
        self.feeds += 1

    def flush(self, is_final):
        self.flushes.append(is_final)
        return self.final_text if is_final else "partial words"

    def reset(self):
        self.resets += 1

    def close(self):
        pass


class _FakeVAD:
    """Speech when the chunk is loud, silence when it is all zeros."""

    def is_speech(self, chunk, sample_rate):
        return bool(np.abs(chunk).max() > 0.1)


SR = 16000
CHUNK = np.full(SR // 10, 0.5, dtype=np.float32)   # 0.1 s of speech
QUIET = np.zeros(SR // 10, dtype=np.float32)       # 0.1 s of silence


@unittest.skipUnless(HAVE_SESSION_DEPS, "sounddevice is not installed (audio.py imports it)")
class SessionTests(unittest.TestCase):
    def _session(self, engine=None, recordings=None):
        return SignifySession(
            engine or _FakeEngine(),
            vad=_FakeVAD(),
            sample_rate=SR,
            partial_interval_s=0.5,
            silence_finalize_s=0.9,
            recordings_dir=recordings or "recordings",  # never written: start() is not called
        )

    def test_speech_then_silence_emits_one_normalised_final(self):
        engine = _FakeEngine(final_text="hello there")
        session = self._session(engine)
        finals, partials = [], []
        session.on_final(lambda r: finals.append(r.text))
        session.on_partial(lambda r: partials.append(r.text))

        for _ in range(10):
            session.feed_audio(CHUNK, SR)          # 1.0 s of speech
        self.assertGreaterEqual(len(partials), 1)
        self.assertEqual(finals, [])
        for _ in range(10):
            session.feed_audio(QUIET, SR)          # silence longer than 0.9 s finalises
        self.assertEqual(finals, ["Hello there."])
        self.assertEqual(session.finalized_sentences(), ("Hello there.",))
        self.assertIn(True, engine.flushes)

    def test_silence_without_speech_emits_nothing(self):
        session = self._session()
        finals = []
        session.on_final(lambda r: finals.append(r.text))
        for _ in range(20):
            session.feed_audio(QUIET, SR)
        self.assertEqual(finals, [])
        self.assertEqual(session.finalized_sentences(), ())

    def test_empty_engine_text_is_not_emitted(self):
        session = self._session(_FakeEngine(final_text=""))
        finals = []
        session.on_final(lambda r: finals.append(r.text))
        for _ in range(10):
            session.feed_audio(CHUNK, SR)
        for _ in range(10):
            session.feed_audio(QUIET, SR)
        self.assertEqual(finals, [])

    def test_clear_forgets_sentences_and_resets_engine(self):
        engine = _FakeEngine()
        session = self._session(engine)
        for _ in range(10):
            session.feed_audio(CHUNK, SR)
        for _ in range(10):
            session.feed_audio(QUIET, SR)
        self.assertEqual(len(session.finalized_sentences()), 1)
        before = engine.resets
        session.clear()
        self.assertEqual(session.finalized_sentences(), ())
        self.assertEqual(engine.resets, before + 1)

    def test_export_writes_txt_and_json_without_a_recording(self):
        engine = _FakeEngine(final_text="good morning")
        session = self._session(engine)
        for _ in range(10):
            session.feed_audio(CHUNK, SR)
        for _ in range(10):
            session.feed_audio(QUIET, SR)
        with tempfile.TemporaryDirectory() as out:
            paths = session.export(out)
            self.assertEqual(paths["txt"].read_text(encoding="utf-8"), "Good morning.")
            data = json.loads(paths["json"].read_text(encoding="utf-8"))
            self.assertEqual(data, {"segments": ["Good morning."]})


class _FakeAudio:
    """Stands in for AudioCapture: records what start() was given and never opens a microphone.

    Like the real capture, it writes a WAV file only when given a path.
    """

    def __init__(self):
        self.started_with = "not started"

    def start(self, wav_path=None):
        self.started_with = wav_path
        if wav_path is not None:
            Path(wav_path).write_bytes(b"RIFF fake wav")

    def pause(self):
        pass

    def resume(self):
        pass

    def stop(self):
        return self.started_with if isinstance(self.started_with, Path) else None

    def get_chunk(self, timeout=None):
        time.sleep(0.01)
        return None


@unittest.skipUnless(HAVE_SESSION_DEPS, "sounddevice is not installed (audio.py imports it)")
class RecordingTests(unittest.TestCase):
    """Recording to a WAV file is opt-in (M3): off by default, visible while on, and export works either way."""

    def _session(self, recordings, **kwargs):
        audio = _FakeAudio()
        session = SignifySession(
            _FakeEngine(final_text="good morning"),
            vad=_FakeVAD(),
            sample_rate=SR,
            partial_interval_s=0.5,
            silence_finalize_s=0.9,
            recordings_dir=recordings,
            audio_factory=lambda: audio,
            **kwargs,
        )
        return session, audio

    def _say_good_morning(self, session):
        for _ in range(10):
            session.feed_audio(CHUNK, SR)
        for _ in range(10):
            session.feed_audio(QUIET, SR)

    def test_recording_is_off_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, audio = self._session(tmp)
            session.start()
            try:
                self.assertIsNone(audio.started_with)  # the microphone was not given a WAV path
                self.assertIsNone(session.wav_path)
                self.assertFalse(session.is_recording)
            finally:
                session.stop()
            self.assertEqual(list(Path(tmp).glob("*.wav")), [])

    def test_transcription_works_with_recording_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, _ = self._session(tmp)
            finals = []
            session.on_final(lambda r: finals.append(r.text))
            session.start()
            self._say_good_morning(session)
            session.stop()
            self.assertEqual(finals, ["Good morning."])

    def test_recording_on_writes_one_wav_in_the_recordings_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, audio = self._session(tmp, record_audio=True)
            session.start()
            try:
                self.assertEqual(Path(audio.started_with).parent, Path(tmp))
                self.assertEqual(session.wav_path, audio.started_with)
                self.assertTrue(session.is_recording)
                session.pause()
                self.assertFalse(session.is_recording)  # no audio is written while paused
                session.resume()
                self.assertTrue(session.is_recording)
            finally:
                session.stop()
            self.assertFalse(session.is_recording)
            self.assertEqual(len(list(Path(tmp).glob("*.wav"))), 1)

    def test_export_without_a_recording_writes_only_text_named_for_the_session(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
            session, _ = self._session(tmp)
            session.start()
            self._say_good_morning(session)
            session.stop()
            paths = session.export(out)
            names = sorted(p.name for p in Path(out).iterdir())
            self.assertEqual(names, sorted([paths["txt"].name, paths["json"].name]))
            self.assertTrue(paths["txt"].name.startswith("session_"), paths["txt"].name)
            self.assertEqual(paths["txt"].read_text(encoding="utf-8"), "Good morning.")

    def test_export_with_a_recording_copies_the_wav_too(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
            session, _ = self._session(tmp, record_audio=True)
            session.start()
            self._say_good_morning(session)
            session.stop()
            paths = session.export(out)
            self.assertEqual(Path(out, session.wav_path.name).read_bytes(), b"RIFF fake wav")
            self.assertEqual(paths["txt"].stem, session.wav_path.stem)


if __name__ == "__main__":
    unittest.main()
