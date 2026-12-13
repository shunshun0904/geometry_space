"""JIS 地域メッシュ（JIS X 0410）のコードと緯度経度の変換。

扱うメッシュ:
    1次メッシュ   4桁  緯度40分  × 経度1度
    2次メッシュ   6桁  緯度5分   × 経度7.5分
    3次メッシュ   8桁  緯度30秒  × 経度45秒   （約1km）
    2分の1メッシュ 9桁  緯度15秒  × 経度22.5秒 （約500m、このコンペの単位）
    4分の1メッシュ 10桁 緯度7.5秒 × 経度11.25秒（約250m）
    100mメッシュ  10桁 3次メッシュを縦横10等分（土地利用細分メッシュで使う）

2分の1メッシュと4分の1メッシュの末尾の数字は、南西=1、南東=2、北西=3、北東=4。
4分の1メッシュと100mメッシュはどちらも10桁なので、桁数からは区別できない。
呼び出し側でどちらかを決めて関数を選ぶ。

緯度経度は秒単位に直して計算する。境界ちょうどの点は北・東側のメッシュに入る。
"""

from __future__ import annotations

import numpy as np

# 各階層の大きさ（秒）
LAT1, LON1 = 2400.0, 3600.0  # 1次
LAT2, LON2 = 300.0, 450.0  # 2次
LAT3, LON3 = 30.0, 45.0  # 3次
LAT_H, LON_H = 15.0, 22.5  # 2分の1
LAT_Q, LON_Q = 7.5, 11.25  # 4分の1
LAT_100, LON_100 = 3.0, 4.5  # 100m

# 境界の判定で浮動小数の誤差に負けないための小さな余裕（秒）
_EPS = 1e-7


def _floor(x: np.ndarray) -> np.ndarray:
    return np.floor(x + _EPS).astype(np.int64)


def latlon_to_mesh9(lat, lon) -> np.ndarray:
    """緯度経度（度）から2分の1地域メッシュ（9桁）の整数コードを返す。"""
    lat_s = np.asarray(lat, dtype=np.float64) * 3600.0
    lon_s = (np.asarray(lon, dtype=np.float64) - 100.0) * 3600.0

    p = _floor(lat_s / LAT1)
    u = _floor(lon_s / LON1)
    lat_r = lat_s - p * LAT1
    lon_r = lon_s - u * LON1

    q = _floor(lat_r / LAT2)
    v = _floor(lon_r / LON2)
    lat_r = lat_r - q * LAT2
    lon_r = lon_r - v * LON2

    r = _floor(lat_r / LAT3)
    w = _floor(lon_r / LON3)
    lat_r = lat_r - r * LAT3
    lon_r = lon_r - w * LON3

    ns = _floor(lat_r / LAT_H)  # 0=南, 1=北
    ew = _floor(lon_r / LON_H)  # 0=西, 1=東
    half = 1 + ew + 2 * ns

    return (((((p * 100 + u) * 10 + q) * 10 + v) * 10 + r) * 10 + w) * 10 + half


def mesh9_to_sw(code) -> tuple[np.ndarray, np.ndarray]:
    """2分の1地域メッシュ（9桁）の南西端の緯度経度（度）を返す。"""
    c = np.asarray(code, dtype=np.int64)
    half = c % 10
    c3 = c // 10
    w = c3 % 10
    r = (c3 // 10) % 10
    v = (c3 // 100) % 10
    q = (c3 // 1000) % 10
    u = (c3 // 10000) % 100
    p = c3 // 1000000
    if np.any((half < 1) | (half > 4)) or np.any((q > 7) | (v > 7)):
        raise ValueError("2分の1地域メッシュのコードではない値が含まれている")
    ns = (half - 1) // 2
    ew = (half - 1) % 2
    lat_s = p * LAT1 + q * LAT2 + r * LAT3 + ns * LAT_H
    lon_s = u * LON1 + v * LON2 + w * LON3 + ew * LON_H
    return lat_s / 3600.0, lon_s / 3600.0 + 100.0


def mesh9_center(code) -> tuple[np.ndarray, np.ndarray]:
    """2分の1地域メッシュ（9桁）の中心の緯度経度（度）を返す。"""
    lat, lon = mesh9_to_sw(code)
    return lat + LAT_H / 7200.0, lon + LON_H / 7200.0


def mesh9_shift(code, dy: int, dx: int) -> np.ndarray:
    """2分の1地域メッシュを南北に dy、東西に dx 個ずらしたメッシュのコード。

    dy は北が正、dx は東が正。中心点をずらして、もう一度コードに直す。
    """
    lat, lon = mesh9_center(code)
    return latlon_to_mesh9(lat + dy * LAT_H / 3600.0, lon + dx * LON_H / 3600.0)


def mesh9_neighbors(code) -> dict[tuple[int, int], np.ndarray]:
    """周囲8メッシュと自分自身のコード。キーは (dy, dx)、(0, 0) が自分。"""
    return {(dy, dx): mesh9_shift(code, dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)}


def mesh9_offset(code_from, code_to) -> tuple[np.ndarray, np.ndarray]:
    """code_from から見た code_to の位置 (dy, dx)（メッシュの個数）。"""
    lat0, lon0 = mesh9_sw_seconds(code_from)
    lat1, lon1 = mesh9_sw_seconds(code_to)
    dy = np.rint((lat1 - lat0) / LAT_H).astype(np.int64)
    dx = np.rint((lon1 - lon0) / LON_H).astype(np.int64)
    return dy, dx


def mesh9_sw_seconds(code) -> tuple[np.ndarray, np.ndarray]:
    """南西端の緯度と、経度から100度を引いた値（どちらも秒）。差を取る計算用。"""
    lat, lon = mesh9_to_sw(code)
    return lat * 3600.0, (lon - 100.0) * 3600.0


def mesh250_to_mesh9(code) -> np.ndarray:
    """4分の1地域メッシュ（10桁）を含む2分の1地域メッシュ（9桁）。"""
    return np.asarray(code, dtype=np.int64) // 10


def mesh100_to_mesh9(code) -> np.ndarray:
    """100mメッシュ（3次メッシュ＋縦横1桁ずつの10桁）を含む2分の1地域メッシュ（9桁）。

    末尾2桁は南からの行番号（0〜9）と西からの列番号（0〜9）。
    """
    c = np.asarray(code, dtype=np.int64)
    col = c % 10
    row = (c // 10) % 10
    third = c // 100
    half = 1 + (col >= 5).astype(np.int64) + 2 * (row >= 5).astype(np.int64)
    return third * 10 + half


def mesh9_to_mesh3(code) -> np.ndarray:
    """2分の1地域メッシュ（9桁）を含む3次メッシュ（8桁）。"""
    return np.asarray(code, dtype=np.int64) // 10


def mesh9_to_mesh1(code) -> np.ndarray:
    """2分の1地域メッシュ（9桁）を含む1次メッシュ（4桁）。"""
    return np.asarray(code, dtype=np.int64) // 100000


def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    """2点間の大円距離（メートル）。"""
    r = 6371008.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))
