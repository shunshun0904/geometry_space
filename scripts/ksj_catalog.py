"""国土数値情報のデータごとに、ダウンロードできるファイルの一覧を作って保存・表示する。

例:
    python scripts/ksj_catalog.py S12-2024 L01-2026 mesh500r6
    python scripts/ksj_catalog.py --all-default
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gs import paths  # noqa: E402
from gs.ksj.catalog import load_catalog  # noqa: E402

# 特徴量の候補として調べるデータ
DEFAULT_DATASETS = [
    "mesh500r6",  # 500mメッシュ別将来推計人口（2020年国勢調査の人口を含む）
    "mesh250r6",  # 250mメッシュ別将来推計人口
    "S12-2024",  # 駅別乗降客数
    "N02-2025",  # 鉄道
    "L01-2026",  # 地価公示
    "L02-2026",  # 都道府県地価調査
    "L03-b-2021",  # 土地利用細分メッシュ（100m）
    "L03-b-u-2021",  # 都市地域土地利用細分メッシュ（100m）
    "A29-2019",  # 用途地域
    "A55-2024",  # 都市計画決定情報
    "A16-2020",  # DID人口集中地区
    "A09",  # 都市地域
    "A50-2020",  # 立地適正化計画区域
    "N03-2026",  # 行政区域
    "P11-2022",  # バス停留所
    "P36-2023",  # 高速バス停留所
    "N06-2025",  # 高速道路時系列
    "N04",  # 道路密度・道路延長メッシュ
    "P33",  # 集客施設
    "P04-2020",  # 医療機関
    "P29-2023",  # 学校
    "P14-2023",  # 福祉施設
    "P05-2022",  # 市町村役場等及び公的集会施設
    "P27",  # 文化施設
    "P30",  # 郵便局
    "P13",  # 都市公園
    "P12-2014",  # 観光資源
    "P09",  # 宿泊容量メッシュ
    "P07-2016",  # 燃料給油所
    "P35",  # 道の駅
    "C28-2021",  # 空港
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--all-default", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    datasets = DEFAULT_DATASETS if args.all_default else args.datasets
    if not datasets:
        ap.error("データIDを指定するか --all-default を付ける")

    out = {}
    for ds in datasets:
        try:
            files = load_catalog(ds, paths.KSJ_PAGES, refresh=args.refresh)
        except Exception as e:  # ページが無いIDなど
            print(f"[{ds}] 取得できない: {e}")
            continue
        out[ds] = [f.to_dict() for f in files]
        national = [f for f in files if f.region == "全国"]
        years = sorted({f.year for f in files if f.year}, reverse=True)
        print(f"[{ds}] ファイル {len(files)} 件 / 年度 {years[:3]} / 全国ファイル {len(national)} 件")
        for f in national[:4]:
            print(f"    全国 {f.year} {f.fmt} {f.size} {f.filename}")
        if not national and files:
            f = files[0]
            print(f"    例: {f.region} {f.year} {f.fmt} {f.size} {f.filename}")

    dest = paths.DATA / "ksj" / "catalog.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(dest.read_text()) if dest.exists() else {}
    prev.update(out)
    dest.write_text(json.dumps(prev, ensure_ascii=False, indent=1))
    print(f"保存: {dest}")


if __name__ == "__main__":
    main()
