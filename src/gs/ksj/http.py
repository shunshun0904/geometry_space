"""国土数値情報サイトからの取得。HTTPS_PROXY と CA の設定は環境変数に従う。"""

from __future__ import annotations

import shutil
import time
import urllib.request
from pathlib import Path

USER_AGENT = "geometry-space/0.1 (research; python-urllib)"


def _open(url: str, timeout: float):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(req, timeout=timeout)


def fetch_bytes(url: str, timeout: float = 120.0, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            with _open(url, timeout) as res:
                return res.read()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("unreachable")


def download(url: str, dest: Path, timeout: float = 600.0, retries: int = 4) -> Path:
    """url を dest に保存する。既にあれば取得しない。途中のファイルは .part に書く。"""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with _open(url, timeout) as res, open(tmp, "wb") as f:
                shutil.copyfileobj(res, f, length=1 << 20)
            tmp.replace(dest)
            return dest
        except Exception:
            if tmp.exists():
                tmp.unlink()
            if attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("unreachable")
