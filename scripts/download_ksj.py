"""国土数値情報のうち、特徴量に使うデータをダウンロードする。

使い方（リポジトリの直下で）:
    python -I scripts/download_ksj.py --data data [--only landuse,station]

- 置き場所は data/external/ksj/<キー>/（data/ は Git に入らない）。
- 版は、事案の開業より前の時点のものを選んだ。コンペの README では国土数値情報の版は
  問わないとされているが、開業後の様子が入らないようにするため。
- 土地利用細分メッシュは、事案のメッシュから 2 マス以内を含む 1 次メッシュの分だけを取る。
- すでにあり、大きさが合うファイルは取り直さない。
"""
import argparse
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meshcode  # noqa: E402

PAGE = "https://nlftp.mlit.go.jp/ksj/gml/datalist/KsjTmplt-{}.html"

# キー: (データのページ, 取るファイル名の正規表現, 名前)
DATASETS = {
    "pop500": ("mesh500r6", r"500m_mesh_2024_SHP\.zip", "500mメッシュ別将来推計人口（R6国政局推計、令和2年国勢調査が基準）"),
    "landuse": ("L03-b-2021", r"L03-b-21_(\d{4})-jgd2011_GML\.zip", "土地利用細分メッシュ（2021年度）"),
    "station": ("S12-2024", r"S12-23_GML\.zip", "駅別乗降客数（2022年の版）"),
    "busstop": ("P11-2022", r"P11-22_SHP\.zip", "バス停留所（2022年度）"),
    "landprice": ("L01-2026", r"L01-23_GML\.zip", "地価公示（2023年1月1日時点）"),
    "zoning": ("A29-2019", r"A29-19_(\d{2})_GML\.zip", "用途地域（2019年度）"),
    "did": ("A16-2020", r"A16-20_GML\.zip", "人口集中地区（2020年）"),
}

# データといっしょに取るもの: 用途地域は市区町村ごとに利用条件が違うので、その一覧（PDF）も取る
EXTRA = {
    "zoning": [("zoning_terms.pdf", "https://nlftp.mlit.go.jp/ksj/gml/datalist/Situation_of_the_data_collection_RestrictedZoneData.pdf")],
}

DOWNLD = re.compile(r"DownLd\(\s*'([^']*)'\s*,\s*'([^']*)'\s*,\s*'([^']*)'")


def needed_first_meshes(data_dir: Path):
    """事案のメッシュ（9 メッシュ）から 2 マス以内を含む 1 次メッシュ"""
    codes = pd.read_csv(data_dir / "mesh500_latlon.csv", dtype={"mesh500": str}).mesh500.astype(np.int64).to_numpy()
    r, c = meshcode.mesh500_to_rc(codes)
    out = set()
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            out |= set(meshcode.first_mesh(meshcode.rc_to_mesh500(r + dr, c + dc)).tolist())
    return out


def list_files(session, page_code, pattern):
    url = PAGE.format(page_code)
    html = session.get(url, timeout=60)
    html.raise_for_status()
    html.encoding = "utf-8"
    rx = re.compile(pattern)
    files = {}
    for size, name, path in DOWNLD.findall(html.text):
        if rx.fullmatch(name):
            files[name] = (urljoin(url, path), size)
    return files


def download(session, url, dest: Path):
    tmp = dest.with_suffix(dest.suffix + ".part")
    with session.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        if dest.exists() and total and dest.stat().st_size == total:
            return "skip"
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    if total and tmp.stat().st_size != total:
        raise IOError(f"大きさが合わない: {dest.name}")
    tmp.replace(dest)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="提供データのあるディレクトリ")
    ap.add_argument("--only", default="", help="取るデータのキー（カンマ区切り）。省くとすべて")
    args = ap.parse_args()
    data_dir = Path(args.data)
    keys = [k for k in args.only.split(",") if k] or list(DATASETS)
    session = requests.Session()
    session.headers["User-Agent"] = "geometry-space-research/0.1"
    for key in keys:
        page, pattern, title = DATASETS[key]
        files = list_files(session, page, pattern)
        if key == "landuse":
            need = needed_first_meshes(data_dir)
            files = {n: v for n, v in files.items() if int(re.fullmatch(pattern, n).group(1)) in need}
        if not files:
            raise SystemExit(f"{key}: ファイルが見つからない（ページの形が変わった可能性）")
        out = data_dir / "external" / "ksj" / key
        out.mkdir(parents=True, exist_ok=True)
        print(f"{key}: {title} … {len(files)} ファイル", flush=True)
        for name, url in EXTRA.get(key, []):
            files[name] = (url, "?")
        for name, (url, size) in sorted(files.items()):
            dest = out / name
            for attempt in range(4):
                try:
                    st = download(session, url, dest)
                    break
                except (requests.RequestException, IOError) as e:
                    if attempt == 3:
                        raise
                    print(f"  再試行 {name}: {e}", flush=True)
                    time.sleep(2 ** attempt)
            if st == "ok":
                print(f"  {name} ({size})", flush=True)
            time.sleep(0.2)


if __name__ == "__main__":
    main()
