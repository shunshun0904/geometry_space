"""国土数値情報ダウンロードサイトの各データのページから、ダウンロードできるファイルの一覧を作る。

ページ: https://nlftp.mlit.go.jp/ksj/gml/datalist/KsjTmplt-<データID>.html
ファイルの行には DownLd('サイズ','ファイル名','パス',this) が書かれている。
同じ行のセルに地域（全国・都道府県名など）、形式、測地系、年度が並ぶ。
"""

from __future__ import annotations

import html
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urljoin

from gs.ksj.http import fetch_bytes

BASE = "https://nlftp.mlit.go.jp"
PAGE_URL = BASE + "/ksj/gml/datalist/KsjTmplt-{dataset}.html"

_DOWNLD = re.compile(r"DownLd\(\s*'([^']*)'\s*,\s*'([^']*)'\s*,\s*'([^']*)'")
_ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
_TD = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


@dataclass
class KsjFile:
    dataset: str
    region: str
    year: str
    fmt: str
    size: str
    filename: str
    url: str
    cells: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _clean(cell: str) -> str:
    return html.unescape(_SPACE.sub(" ", _TAG.sub(" ", cell))).strip()


def parse_page(dataset: str, page: str) -> list[KsjFile]:
    """パスは '/ksj/...' の絶対パスと '../data/...' の相対パスの両方がある。ページの URL を基準に解決する。"""
    page_url = PAGE_URL.format(dataset=dataset)
    files: list[KsjFile] = []
    for row in _ROW.findall(page):
        m = _DOWNLD.search(row)
        if not m:
            continue
        size, filename, path = m.groups()
        cells = [_clean(c) for c in _TD.findall(row)]
        year = next((c for c in cells if re.search(r"\d{4}年", c)), "")
        fmt = next((c for c in cells if c.endswith("形式")), "")
        region = cells[0] if cells else ""
        files.append(
            KsjFile(
                dataset=dataset,
                region=region,
                year=year,
                fmt=fmt,
                size=size,
                filename=filename,
                url=urljoin(page_url, path),
                cells=cells,
            )
        )
    return files


def load_catalog(dataset: str, cache_dir: Path, refresh: bool = False) -> list[KsjFile]:
    """データのページを取得して（キャッシュがあればそれを使って）ファイル一覧を返す。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"KsjTmplt-{dataset}.html"
    if refresh or not cache.exists():
        cache.write_bytes(fetch_bytes(PAGE_URL.format(dataset=dataset)))
    page = cache.read_bytes().decode("utf-8", "replace")
    return parse_page(dataset, page)
