"""国土数値情報の特徴量を、対象メッシュ（9桁）ごとに作って保存する。

例:
    # 対象メッシュの一覧（1行1コード、または mesh 列を持つ CSV）から
    python scripts/build_ksj_features.py --meshes data/interim/target_meshes.csv
    # 動作確認用: いくつかの地点の周囲 9 メッシュで
    python scripts/build_ksj_features.py --demo
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gs import mesh, paths  # noqa: E402
from gs.ksj.features import KsjFeatures  # noqa: E402

DEMO_POINTS = {
    "東京駅": (35.681236, 139.767125),
    "郊外の幹線道路沿い（千葉県）": (35.6500, 140.0400),
    "地方都市（松江）": (35.4680, 133.0480),
    "農村部（北海道）": (43.2000, 143.2000),
}


def read_meshes(path: Path) -> np.ndarray:
    if path.suffix == ".csv":
        df = pd.read_csv(path)
        col = "mesh" if "mesh" in df.columns else df.columns[0]
        return df[col].astype("int64").to_numpy()
    return np.array([int(x) for x in path.read_text().split()], dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meshes", type=Path)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--groups", default=",".join(KsjFeatures.GROUPS))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    if args.demo:
        centers = [int(mesh.latlon_to_mesh9(lat, lon)) for lat, lon in DEMO_POINTS.values()]
        codes = np.unique(np.concatenate([np.array(list(map(int, mesh.mesh9_neighbors(c).values()))) for c in centers]))
        out = args.out or paths.KSJ_FEATURES / "ksj_features_demo.parquet"
    elif args.meshes:
        codes = np.unique(read_meshes(args.meshes))
        out = args.out or paths.KSJ_FEATURES / "ksj_features.parquet"
    else:
        ap.error("--meshes か --demo を指定する")

    t = time.time()
    print(f"対象メッシュ {len(codes)} 件")
    feats = KsjFeatures(codes).build(groups=args.groups.split(","))
    out.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out)
    print(f"特徴量 {feats.shape[1]} 列を保存: {out}（{time.time() - t:.0f} 秒）")
    if args.demo:
        centers_df = feats.loc[centers]
        centers_df.index = list(DEMO_POINTS)
        with pd.option_context("display.max_rows", 200, "display.width", 200):
            print(centers_df.T.round(2).to_string())


if __name__ == "__main__":
    main()
