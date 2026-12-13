"""国土数値情報のファイルを、ksj_catalog.py で作った一覧から条件で選んでダウンロードする。

例:
    # 全国ファイルの最新年度
    python scripts/ksj_download.py S12-2024 --region 全国 --latest
    # 年度と形式を指定
    python scripts/ksj_download.py mesh500r6 --region 全国 --fmt シェープ形式
    # 都道府県別ファイルの最新年度をすべて
    python scripts/ksj_download.py A29-2019 --latest
    # 一覧を出すだけ
    python scripts/ksj_download.py L03-b-2021 --latest --dry-run
"""

from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gs import paths  # noqa: E402
from gs.ksj.catalog import load_catalog  # noqa: E402
from gs.ksj.http import download  # noqa: E402


def size_mb(size: str) -> float:
    m = re.match(r"([\d.]+)\s*(KB|MB|GB)", size.strip(), re.I)
    if not m:
        return 0.0
    v, unit = float(m.group(1)), m.group(2).upper()
    return v / 1024 if unit == "KB" else v * 1024 if unit == "GB" else v


def year_num(year: str) -> int:
    m = re.search(r"(\d{4})年", year)
    return int(m.group(1)) if m else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--region", help="地域のセルと一致するものだけ（例: 全国、東京都、5339）")
    ap.add_argument("--year", type=int, help="年度（西暦）")
    ap.add_argument("--latest", action="store_true", help="最新年度だけ")
    ap.add_argument("--fmt", help="形式のセルに含まれる文字（例: シェープ）")
    ap.add_argument("--name", help="ファイル名に含まれる文字")
    ap.add_argument("--exclude-national", action="store_true", help="全国ファイルを除く")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files = load_catalog(args.dataset, paths.KSJ_PAGES)
    if args.region:
        files = [f for f in files if f.region == args.region]
    if args.exclude_national:
        files = [f for f in files if f.region != "全国"]
    if args.fmt:
        files = [f for f in files if args.fmt in f.fmt]
    if args.name:
        files = [f for f in files if args.name in f.filename]
    if args.year:
        files = [f for f in files if year_num(f.year) == args.year]
    if args.latest and files:
        latest = max(year_num(f.year) for f in files)
        files = [f for f in files if year_num(f.year) == latest]

    total = sum(size_mb(f.size) for f in files)
    print(f"[{args.dataset}] {len(files)} ファイル、合計 {total:.1f} MB")
    for f in files[:10]:
        print(f"    {f.region} {f.year} {f.fmt} {f.size} {f.filename}")
    if len(files) > 10:
        print(f"    ...ほか {len(files) - 10} ファイル")
    if args.dry_run or not files:
        return

    dest_dir = paths.KSJ_RAW / args.dataset
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(download, f.url, dest_dir / f.filename) for f in files]
        for f, fut in zip(files, futs):
            try:
                fut.result()
            except Exception as e:
                print(f"    失敗: {f.filename}: {e}")
    print(f"保存先: {dest_dir}")


if __name__ == "__main__":
    main()
