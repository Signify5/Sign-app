"""SHA-256 pins for the fixed-content downloads, and the checks that enforce them.

Each file below was downloaded once from its URL and hashed. A file that does not match its pin is never used
or extracted: it is removed and an IntegrityError says what happened. Stdlib only (netretry is stdlib too),
because setup.py imports this module before the virtual environment exists.

Upstream files can change in these ways:
- WLASL metadata: the URL points at a fixed commit, so the bytes cannot change.
- Vosk model: alphacephei.com serves a fixed file name with no version in it. If it is re-published, the
  pin fails; check the new file, then update the pin here.
- MediaPipe models: Google's "float16/1" path is a version. A new model would use a new path and a new pin.
- ASL-LEX (osf.io/download/9nygd): OSF resolves this link to the latest version of the file, so a new upload
  would fail the pin.
Bulk video downloads (WLASL, Signbank, add_signbank) are not pinned; setup_clips.py explains why.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Dict, Tuple, Union

from gloss_to_asl.netretry import download

# vosk-model-small-en-us-0.15.zip (41,205,931 bytes). Alphacephei publishes no hash. The same SHA-256 comes
# from two independent Hugging Face mirrors (LFS metadata: ambind/vosk-model-small-en-us-0.15 and
# tech-guy-1991-A/vosk-model-small-en-us-0.15).
VOSK_MODEL_ZIP_SHA256 = "30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498"

# hand_landmarker.task (7,819,105 bytes). MD5 matches the Google Cloud Storage object metadata
# (x-goog-hash md5=FTGEMOo4UWcP6ZFBFqnPrQ==).
HAND_LANDMARKER_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"

# pose_landmarker_lite.task (5,777,746 bytes). MD5 matches the Google Cloud Storage object metadata
# (x-goog-hash md5=BKdd33yBGsehpFIyZt19iA==).
POSE_LANDMARKER_LITE_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"

# ASL-LEX signdata.csv (2,010,308 bytes). SHA-256 and MD5 match the hashes in the OSF file metadata
# (X-Waterbutler-Metadata on https://osf.io/download/9nygd/).
ASLLEX_SIGNDATA_SHA256 = "080ecc3de4b307a04dd9b2c2583c22bc623a5c731ab869d6e3905d4a3540fbd3"

# WLASL_v0.3.json (11,932,637 bytes) at commit d697e87e5d2462286b6f4a9bb0912afc0b67c8c5, the last commit that
# changed the file. Git blob SHA-1 6077d1e4a4ef1e560d38ee3694abe0412f7a6306 (GitHub API) matches the download.
WLASL_JSON_SHA256 = "31ba5a5c421bdbff87494ee22ca6d4e276a8dfac44f43cc9a58b76ed1c4cd684"

PINS: Dict[str, str] = {
    "vosk model zip": VOSK_MODEL_ZIP_SHA256,
    "hand_landmarker.task": HAND_LANDMARKER_SHA256,
    "pose_landmarker_lite.task": POSE_LANDMARKER_LITE_SHA256,
    "ASL-LEX signdata.csv": ASLLEX_SIGNDATA_SHA256,
    "WLASL metadata": WLASL_JSON_SHA256,
}

PathLike = Union[str, Path]
_CHUNK = 1 << 20
_checked: Dict[Tuple[str, int, int, str], bool] = {}  # (path, size, mtime_ns, expected) -> matched


class IntegrityError(RuntimeError):
    pass


def sha256_file(path: PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def is_pinned(path: PathLike, expected: str) -> bool:
    """True if the file exists and matches. A file already checked and unchanged is not hashed again."""
    path = Path(path)
    if not path.is_file():
        return False
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns, expected)
    if key not in _checked:
        _checked[key] = sha256_file(path) == expected
    return _checked[key]


def verify(path: PathLike, expected: str, what: str) -> Path:
    """Returns the path if it matches its pin. Otherwise removes the file and raises IntegrityError."""
    path = Path(path)
    if is_pinned(path, expected):
        return path
    actual = sha256_file(path)
    path.unlink(missing_ok=True)
    raise IntegrityError(
        f"{what}: SHA-256 is {actual}, expected {expected}. The file was removed, so it will not be used. "
        "Check the network, then run the same command again."
    )


def download_pinned(url: str, dest: Path, expected: str, what: str, **kwargs) -> Path:
    """Downloads url to dest and checks it against the pin before anyone uses it.

    A matching file already at dest is kept. A file that does not match is removed first, so a bad copy left by
    an earlier run is never reused.
    """
    dest = Path(dest)
    if is_pinned(dest, expected):
        return dest
    if dest.exists():
        print(f"{what}: {dest} does not match its pinned SHA-256; removing it and downloading again",
              file=sys.stderr, flush=True)
        dest.unlink()
    download(url, dest, **kwargs)
    return verify(dest, expected, what)
