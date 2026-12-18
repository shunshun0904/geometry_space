"""JIS X 0410 の地域メッシュの計算（2分の1地域メッシュ＝約500m、10分の1細分＝約100m）。

500m メッシュは、緯度 15 秒 × 経度 22.5 秒の格子として、整数の (行, 列) に直して扱う。
  行 = floor(緯度 × 240)、列 = floor((経度 − 100) × 160)
こうすると、隣のメッシュは (行 ± 1, 列 ± 1) で求められる（1次メッシュの境目もまたげる）。
"""
import numpy as np

LAT500 = 15 / 3600  # 500m メッシュの高さ（度）
LON500 = 22.5 / 3600  # 500m メッシュの幅（度）


def _digits(codes, n):
    c = np.asarray(codes, dtype=np.int64)
    out = []
    for _ in range(n):
        out.append(c % 10)
        c = c // 10
    return out[::-1]  # 上の桁から


def mesh500_to_rc(codes):
    """500m メッシュコード（9 桁）→ (行, 列)"""
    d = _digits(codes, 9)
    lat1, lon1 = d[0] * 10 + d[1], d[2] * 10 + d[3]
    lat2, lon2, lat3, lon3, q = d[4], d[5], d[6], d[7], d[8]
    row = lat1 * 160 + lat2 * 20 + lat3 * 2 + (q >= 3)
    col = lon1 * 160 + lon2 * 20 + lon3 * 2 + ((q == 2) | (q == 4))
    return row.astype(np.int64), col.astype(np.int64)


def rc_to_mesh500(row, col):
    """(行, 列) → 500m メッシュコード（9 桁の整数）"""
    row = np.asarray(row, dtype=np.int64)
    col = np.asarray(col, dtype=np.int64)
    lat1, r = row // 160, row % 160
    lon1, c = col // 160, col % 160
    lat2, r = r // 20, r % 20
    lon2, c = c // 20, c % 20
    lat3, hr = r // 2, r % 2
    lon3, hc = c // 2, c % 2
    q = 1 + hc + 2 * hr
    return (((lat1 * 100 + lon1) * 100 + lat2 * 10 + lon2) * 100 + lat3 * 10 + lon3) * 10 + q


def latlon_to_rc(lat, lon):
    """緯度経度 → 500m メッシュの (行, 列)"""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    return np.floor(lat * 240).astype(np.int64), np.floor((lon - 100) * 160).astype(np.int64)


def rc_center(row, col):
    """500m メッシュの (行, 列) → 中心の (緯度, 経度)"""
    return (np.asarray(row) + 0.5) / 240, 100 + (np.asarray(col) + 0.5) / 160


def mesh100_to_rc500(codes):
    """100m メッシュコード（10 桁：3次メッシュ 8 桁＋緯度方向 1 桁＋経度方向 1 桁）→ それを含む 500m メッシュの (行, 列)"""
    d = _digits(codes, 10)
    lat1, lon1 = d[0] * 10 + d[1], d[2] * 10 + d[3]
    row100 = lat1 * 800 + d[4] * 100 + d[6] * 10 + d[8]
    col100 = lon1 * 800 + d[5] * 100 + d[7] * 10 + d[9]
    return (row100 // 5).astype(np.int64), (col100 // 5).astype(np.int64)


def first_mesh(codes):
    """500m メッシュコード → 1次メッシュコード（4 桁）"""
    return np.asarray(codes, dtype=np.int64) // 100000


def to_unit_xyz(lat, lon):
    """緯度経度 → 地球を半径 6371km の球としたときの 3 次元座標（m）。近い点どうしの直線距離は、地表の距離とほぼ同じ。"""
    la = np.radians(np.asarray(lat, dtype=float))
    lo = np.radians(np.asarray(lon, dtype=float))
    r = 6_371_000.0
    return np.column_stack([r * np.cos(la) * np.cos(lo), r * np.cos(la) * np.sin(lo), r * np.sin(la)])
