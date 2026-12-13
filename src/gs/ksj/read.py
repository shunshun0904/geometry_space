"""ダウンロードした国土数値情報の zip を展開して、シェープファイルを読む。

- zip の中に都道府県別の zip が入っている（入れ子の）配布形式があるので、再帰的に展開する。
- UTF-8 と Shift-JIS のフォルダが両方あるときは UTF-8 だけを使う。
- 文字コードはフォルダ名で決まらないことがある（UTF-8 のフォルダが無いのに中身が UTF-8 など）。
  UTF-8 として読んでみて、読めなければ cp932（Shift-JIS）で読む。
"""

from __future__ import annotations

import re
import warnings
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio

from gs import paths

EXTRACTED = paths.DATA / "ksj" / "extracted"


def _extract_zip(zpath: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            name = info.filename
            # パスの外に書き出さない
            target = (dest / name).resolve()
            if not str(target).startswith(str(dest.resolve())):
                continue
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as out:
                out.write(src.read())
    for inner in list(dest.rglob("*.zip")):
        sub = inner.with_suffix("")
        if not (sub / ".done").exists():
            _extract_zip(inner, sub)
        inner.unlink()


def extract_dataset(dataset: str) -> Path:
    """data/ksj/raw/<dataset>/*.zip を data/ksj/extracted/<dataset>/ に展開する（済みなら何もしない）。"""
    raw = paths.KSJ_RAW / dataset
    out = EXTRACTED / dataset
    for z in sorted(raw.glob("*.zip")):
        dest = out / z.stem
        if (dest / ".done").exists():
            continue
        _extract_zip(z, dest)
        (dest / ".done").write_text("ok")
    return out


def find_shapefiles(dataset: str, pattern: str | None = None) -> list[Path]:
    root = extract_dataset(dataset)
    shps = sorted(root.rglob("*.shp"))
    if pattern:
        rx = re.compile(pattern)
        shps = [p for p in shps if rx.search(str(p.relative_to(root)))]
    utf8 = [p for p in shps if re.search(r"utf-?8", str(p), re.I)]
    if utf8:
        # 同じ中身の Shift-JIS 版を除く
        shps = utf8
    return shps


def detect_encoding(path: Path) -> str:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pyogrio.read_dataframe(path, encoding="utf-8", read_geometry=False, max_features=200)
        return "utf-8"
    except UnicodeDecodeError:
        return "cp932"


def read_shp(path: Path, columns: list[str] | None = None, read_geometry: bool = True):
    enc = detect_encoding(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pyogrio.read_dataframe(path, encoding=enc, columns=columns, read_geometry=read_geometry)


def read_dataset(
    dataset: str,
    pattern: str | None = None,
    columns: list[str] | None = None,
    read_geometry: bool = True,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """データのシェープファイル（pattern に合うもの）をすべて読んで縦につなげる。"""
    frames = []
    for p in find_shapefiles(dataset, pattern):
        df = read_shp(p, columns=columns, read_geometry=read_geometry)
        df["_source"] = p.name
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"{dataset}: シェープファイルが見つからない（pattern={pattern}）")
    out = pd.concat(frames, ignore_index=True)
    if read_geometry:
        crs = frames[0].crs
        out = gpd.GeoDataFrame(out, geometry="geometry", crs=crs)
    return out


def point_latlon(gdf: gpd.GeoDataFrame) -> tuple[pd.Series, pd.Series]:
    """点・線・面のどれでも、代表点（線と面は重心）の緯度経度を返す。測地系は JGD2000/2011 のまま。"""
    geom = gdf.geometry
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pts = geom.where(geom.geom_type == "Point", geom.centroid)
    return pts.y, pts.x
