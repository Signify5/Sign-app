"""Downloads with a timeout and retries for transient failures.

Transient failures are retried with exponential backoff (1 s, 2 s, 4 s): connection errors, timeouts, and HTTP
408, 429 and 5xx. Permanent failures are raised at once, for example HTTP 404 or a bad certificate.
"""
from __future__ import annotations

import logging
import shutil
import socket
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional, TypeVar

T = TypeVar("T")
TRIES = 4
BASE_DELAY_S = 1.0
DEFAULT_TIMEOUT_S = 60.0
log = logging.getLogger(__name__)


def is_transient(exc: BaseException) -> bool:
    code = getattr(exc, "code", None)  # urllib HTTPError
    if code is None:
        code = getattr(getattr(exc, "response", None), "status_code", None)  # requests HTTPError
    if isinstance(code, int):
        return code in (408, 429) or code >= 500
    if isinstance(exc, ssl.SSLError):
        return False
    if isinstance(exc, urllib.error.URLError):
        return not isinstance(exc.reason, ssl.SSLError)
    if isinstance(exc, (TimeoutError, socket.timeout, ConnectionError)):
        return True
    # requests raises its own classes; its SSL errors are a subclass of ConnectionError, so match by exact name.
    return type(exc).__name__ in {"ConnectionError", "Timeout", "ConnectTimeout", "ReadTimeout", "ChunkedEncodingError"}


def retry(action: Callable[[], T], what: str, tries: int = TRIES, base: float = BASE_DELAY_S,
          sleep: Callable[[float], None] = time.sleep) -> T:
    for attempt in range(1, tries + 1):
        try:
            return action()
        except Exception as exc:
            if attempt >= tries or not is_transient(exc):
                raise
            wait = base * 2 ** (attempt - 1)
            log.warning("%s failed (%s); retry %d of %d in %.0f s", what, exc, attempt, tries - 1, wait)
            close = getattr(exc, "close", None)  # release the connection of the failed HTTP response
            if callable(close):
                close()
            sleep(wait)
    raise AssertionError("unreachable")


def fetch_bytes(url: str, user_agent: Optional[str] = None, timeout: float = DEFAULT_TIMEOUT_S,
                sleep: Callable[[float], None] = time.sleep) -> bytes:
    headers = {"User-Agent": user_agent} if user_agent else {}

    def once() -> bytes:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if not data:
            raise ConnectionError("empty response")
        return data

    return retry(once, f"download {url}", sleep=sleep)


def download(url: str, dest: Path, timeout: float = DEFAULT_TIMEOUT_S,
             sleep: Callable[[float], None] = time.sleep) -> Path:
    """Saves url to dest through a .part file, so a failed download never leaves a partial file behind."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")

    def once() -> None:
        with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as resp, open(tmp, "wb") as fh:
            shutil.copyfileobj(resp, fh)  # a cut-off body ends early without an error, so check the size below
            expected = resp.headers.get("Content-Length")
        got = tmp.stat().st_size
        if got == 0 or (expected is not None and got != int(expected)):
            tmp.unlink(missing_ok=True)
            raise ConnectionError(f"incomplete download ({got} of {expected or '?'} bytes)")

    try:
        retry(once, f"download {url}", sleep=sleep)
    except BaseException:  # give up for good: remove the partial .part file too
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dest)
    return dest
