"""メッシュ単位の特徴量を作るための共通処理。

- 点のデータをメッシュごとに数える・合計する
- 周囲のメッシュ（3×3、5×5 など）で合計する
- メッシュの中心から最寄りの点までの距離、半径内の点の数・合計
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from gs import mesh

EARTH_R = 6371008.8


def points_to_mesh(lat, lon, values=None, how: str = "count") -> pd.Series:
    """点をメッシュ（9桁）ごとに集計する。how は count / sum / max / mean。"""
    codes = mesh.latlon_to_mesh9(lat, lon)
    if how == "count" or values is None:
        return pd.Series(codes).value_counts().sort_index()
    s = pd.Series(np.asarray(values, dtype=np.float64), index=codes)
    return getattr(s.groupby(level=0), how)().sort_index()


def window_sum(per_mesh: pd.Series, codes, radius: int = 1, fill: float = 0.0) -> np.ndarray:
    """各 code を中心にした (2*radius+1)^2 個のメッシュでの合計。per_mesh はメッシュをキーにした値。"""
    codes = np.asarray(codes, dtype=np.int64)
    total = np.zeros(len(codes), dtype=np.float64)
    lookup = per_mesh.to_dict()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = mesh.mesh9_shift(codes, dy, dx)
            total += np.array([lookup.get(int(c), fill) for c in shifted], dtype=np.float64)
    return total


def window_values(per_mesh: pd.Series, codes, dy: int, dx: int, fill: float = np.nan) -> np.ndarray:
    """各 code から (dy, dx) ずれたメッシュの値。"""
    shifted = mesh.mesh9_shift(np.asarray(codes, dtype=np.int64), dy, dx)
    lookup = per_mesh.to_dict()
    return np.array([lookup.get(int(c), fill) for c in shifted], dtype=np.float64)


class PointIndex:
    """点の集合に対する最寄り・半径内の検索（大円距離）。"""

    def __init__(self, lat, lon, values=None):
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        ok = np.isfinite(lat) & np.isfinite(lon)
        self.lat, self.lon = lat[ok], lon[ok]
        self.values = None if values is None else np.asarray(values, dtype=np.float64)[ok]
        self.tree = BallTree(np.radians(np.c_[self.lat, self.lon]), metric="haversine")

    def nearest(self, lat, lon, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """最寄り k 点までの距離（m）と点の番号。"""
        q = np.radians(np.c_[np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)])
        k = min(k, len(self.lat))
        dist, idx = self.tree.query(q, k=k)
        return dist * EARTH_R, idx

    def within(self, lat, lon, radius_m: float) -> list[np.ndarray]:
        q = np.radians(np.c_[np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)])
        return list(self.tree.query_radius(q, r=radius_m / EARTH_R))

    def count_within(self, lat, lon, radius_m: float) -> np.ndarray:
        return np.array([len(i) for i in self.within(lat, lon, radius_m)], dtype=np.float64)

    def agg_within(self, lat, lon, radius_m: float, how: str = "sum") -> np.ndarray:
        if self.values is None:
            raise ValueError("値の無い点の集合では集計できない")
        out = np.full(len(np.atleast_1d(lat)), np.nan)
        for i, idx in enumerate(self.within(lat, lon, radius_m)):
            if len(idx):
                v = self.values[idx]
                v = v[np.isfinite(v)]
                if len(v):
                    out[i] = getattr(np, how)(v)
        if how == "sum":
            out = np.nan_to_num(out, nan=0.0)
        return out


def mesh_centers(codes) -> tuple[np.ndarray, np.ndarray]:
    return mesh.mesh9_center(np.asarray(codes, dtype=np.int64))
