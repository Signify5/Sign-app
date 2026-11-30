from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

CLIPS_DIR = Path("clips")
DATASETS_DIR = Path("datasets")
WLASL_DIR = DATASETS_DIR / "wlasl"
INDEX_FILENAME = "index.json"
INDEX_VERSION = 1

# Gloss names and clip ids come from upstream data and become file names. Only these forms are accepted:
# letters, digits, space, hyphen and apostrophe for a gloss (the WLASL and Signbank forms), and letters,
# digits, underscore and hyphen for an id. No dots or slashes, so "..", "/" and "\" cannot appear.
SAFE_GLOSS = re.compile(r"[A-Za-z0-9' -]+")
SAFE_ID = re.compile(r"[A-Za-z0-9_-]+")


class ClipIndexError(RuntimeError):
    pass


def is_safe_name(value: object, pattern: "re.Pattern[str]") -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def child_path(base: Path, *parts: str) -> Path:
    """base / parts. Refuses empty parts, dot names and separators, and any result outside base after resolving."""
    for part in parts:
        if not part or part in (".", "..") or "/" in part or "\\" in part:
            raise ValueError(f"unsafe path part {part!r}")
    path = base.joinpath(*parts)
    if not path.resolve().is_relative_to(base.resolve()):
        raise ValueError(f"{path} is outside {base}")
    return path


@dataclass(frozen=True)
class Clip:
    gloss: str
    path: str
    clip_id: str
    signer_id: Optional[int] = None
    quality: float = 0.0
    faults: int = 0


def normalize_gloss(gloss: str) -> str:
    return gloss.strip().upper()


# Clips chosen by hand when the quality ranking picks the wrong sign location.
# UNCLE: the top-ranked clip is signed at chin height (like AUNT); this one is at the forehead.
PREFERRED = {"uncle": "wlasl-60457"}


class ClipIndex:

    def __init__(self, clips: Iterable[Clip], letters: Optional[Dict[str, Clip]] = None) -> None:
        self._by_gloss: Dict[str, List[Clip]] = {}
        for clip in clips:
            self._by_gloss.setdefault(normalize_gloss(clip.gloss), []).append(clip)

        signer_coverage: Dict[int, int] = {}
        for group in self._by_gloss.values():
            for signer in {c.signer_id for c in group if c.signer_id is not None}:
                signer_coverage[signer] = signer_coverage.get(signer, 0) + 1

        def rank(clip: Clip):
            coverage = signer_coverage.get(clip.signer_id, 0) if clip.signer_id is not None else 0
            return (clip.faults, -round(clip.quality, 1), -coverage, clip.clip_id)

        for group in self._by_gloss.values():
            group.sort(key=rank)

        for gloss, clip_id in PREFERRED.items():
            group = self._by_gloss.get(normalize_gloss(gloss), [])
            pick = next((c for c in group if c.clip_id == clip_id), None)
            if pick:
                group.remove(pick)
                group.insert(0, pick)

        self._letters = {k.upper(): v for k, v in (letters or {}).items()}

    @property
    def glosses(self) -> List[str]:
        return sorted(self._by_gloss)

    def lookup(self, gloss: str) -> List[Clip]:
        return list(self._by_gloss.get(normalize_gloss(gloss), ()))

    def best(self, gloss: str) -> Optional[Clip]:
        found = self._by_gloss.get(normalize_gloss(gloss))
        return found[0] if found else None

    def letter(self, char: str) -> Optional[Clip]:
        key = char.upper()
        return self._letters.get(key) or self.best(key)

    @classmethod
    def load(cls, path: Union[Path, str] = CLIPS_DIR / INDEX_FILENAME) -> "ClipIndex":
        path = Path(path)
        if path.is_dir():
            path = path / INDEX_FILENAME
        if not path.is_file():
            raise ClipIndexError(f"clip index not found at {path} -- run setup_clips.py first")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ClipIndexError(f"could not read clip index {path}: {exc}") from exc
        if data.get("version") != INDEX_VERSION:
            raise ClipIndexError(f"unsupported clip index version in {path}")

        base = path.parent

        def to_clip(entry: dict) -> Clip:
            entry = dict(entry)
            entry["path"] = str((base / entry["path"]).resolve())
            return Clip(**entry)

        clips = [to_clip(e) for e in data.get("clips", [])]
        letters = {k: to_clip(v) for k, v in data.get("letters", {}).items()}
        return cls(clips, letters)

    @staticmethod
    def write(
        path: Union[Path, str],
        clips: Iterable[Clip],
        letters: Optional[Dict[str, Clip]] = None,
    ) -> None:
        path = Path(path)
        base = path.parent.resolve()

        def to_entry(clip: Clip) -> dict:
            entry = asdict(clip)
            entry["path"] = Path(clip.path).resolve().relative_to(base).as_posix()
            return entry

        payload = {
            "version": INDEX_VERSION,
            "clips": [to_entry(c) for c in clips],
            "letters": {k: to_entry(v) for k, v in (letters or {}).items()},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
