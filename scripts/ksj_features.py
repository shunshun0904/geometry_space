"""国土数値情報から、事案のメッシュごとの特徴量をつくる。

使い方（リポジトリの直下で。先に download_ksj.py でデータを取っておく）:
    python -I scripts/ksj_features.py --data data

出力（data/ は Git に入らない）:
    data/features/ksj_mesh.csv   提供データに出てくる 500m メッシュごとの特徴量
    data/features/ksj_event.csv  事案ごと（事案メッシュの周り 3×3・5×5・7×7 マス）の特徴量

使うデータ（版は開業より前の時点）:
    pop500    500mメッシュ別将来推計人口（R6国政局推計）: 2020年の人口（国勢調査が基準）、2025年の年齢構成
    landuse   土地利用細分メッシュ（2021年度）: 100m メッシュの土地利用を 500m メッシュにまとめた割合
    station   駅別乗降客数（2022年）: 最寄り駅までの距離、近くの駅の乗降客数
    busstop   バス停留所（2022年度）: 近くのバス停の数
    landprice 地価公示（2023年1月1日）: 近くの標準地の価格、商業地かどうか、容積率
    zoning    用途地域（2019年度）: 用途地域の面積の割合（市区町村の利用条件が「オープンデータ公開可」のものだけ）
    did       人口集中地区（2020年）: DID に入る面積の割合、DID の人口密度
"""
import argparse
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meshcode  # noqa: E402

CRS = "EPSG:6668"  # JGD2011 緯度経度


def key_of(row, col):
    return np.asarray(row, dtype=np.int64) * 100000 + np.asarray(col, dtype=np.int64)


def shp_in_zip(z: Path, pattern=r".*\.shp$"):
    names = [n for n in zipfile.ZipFile(z).namelist() if re.match(pattern, n, flags=re.I)]
    if not names:
        raise FileNotFoundError(f"{z} に shp がない")
    # Windows で作られた zip は区切りが「\」のことがある。GDAL は「/」に直せば読める
    return [f"/vsizip/{z.resolve()}/{n.replace(chr(92), '/')}" for n in names]


def extract_once(z: Path, out: Path):
    """入れ子の zip を、まだなら展開する"""
    flag = out / ".done"
    if not flag.exists():
        out.mkdir(parents=True, exist_ok=True)
        zipfile.ZipFile(z).extractall(out)
        flag.touch()
    return out


# ---------------------------------------------------------------- 人口
def load_pop(ksj: Path):
    outer = ksj / "pop500" / "500m_mesh_2024_SHP.zip"
    ex = extract_once(outer, ksj / "pop500" / "extracted")
    cols = ["MESH_ID", "SHICODE", "PTN_2020", "PT00_2025", "PTA_2025", "PTB_2025", "PTC_2025", "HITOKU2025"]
    dfs = []
    for z in sorted(ex.rglob("500m_mesh_2024_*_SHP.zip")):
        for p in shp_in_zip(z):
            dfs.append(pyogrio.read_dataframe(p, read_geometry=False, columns=cols))
    pop = pd.concat(dfs, ignore_index=True)
    pop["key"] = key_of(*meshcode.mesh500_to_rc(pop.MESH_ID.astype(np.int64)))
    # 都道府県の境にかかるメッシュは複数のファイルに出ることがあるので、人口は足し、市区町村は人口の多い方を取る
    pop = pop.sort_values("PTN_2020", ascending=False)
    shi = pop.groupby("key").SHICODE.first()
    hidden = pop.HITOKU2025.fillna("").astype(str).str.strip().eq("*")
    for c in ["PT00_2025", "PTA_2025", "PTB_2025", "PTC_2025"]:
        pop.loc[hidden, c] = np.nan  # 秘匿のメッシュは年齢構成を使わない
    agg = pop.groupby("key").agg(pop2020=("PTN_2020", "sum"), p25=("PT00_2025", "sum"),
                                 a25=("PTA_2025", "sum"), b25=("PTB_2025", "sum"), c25=("PTC_2025", "sum"),
                                 hid=("PT00_2025", lambda s: s.isna().any()))
    for c in ["p25", "a25", "b25", "c25"]:
        agg.loc[agg.hid, c] = np.nan
    agg["shicode"] = shi
    return agg.drop(columns="hid")


# ---------------------------------------------------------------- 土地利用
LANDUSE = {"0100": "rice", "0200": "farm", "0500": "forest", "0600": "waste", "0700": "building",
           "0901": "road", "0902": "rail", "1000": "other", "1100": "water", "1400": "beach", "1500": "sea", "1600": "golf"}


def load_landuse(ksj: Path, need_keys: np.ndarray):
    parts = []
    for z in sorted((ksj / "landuse").glob("L03-b-21_*-jgd2011_GML.zip")):
        for p in shp_in_zip(z):
            df = pyogrio.read_dataframe(p, read_geometry=False, columns=["L03b_001", "L03b_002"])
            k = key_of(*meshcode.mesh100_to_rc500(df.L03b_001.astype(np.int64)))
            m = np.isin(k, need_keys)
            parts.append(pd.DataFrame({"key": k[m], "lu": df.L03b_002.to_numpy()[m]}))
    lu = pd.concat(parts, ignore_index=True)
    lu["lu"] = lu.lu.map(LANDUSE).fillna("unknown")
    tab = pd.crosstab(lu.key, lu.lu)
    n = tab.sum(axis=1)
    share = tab.div(n, axis=0)
    share.columns = [f"lu_{c}" for c in share.columns]
    share["lu_cells"] = n
    return share


# ---------------------------------------------------------------- 点のデータ
def load_stations(ksj: Path):
    p = f"/vsizip/{(ksj / 'station' / 'S12-23_GML.zip').resolve()}/UTF-8/S12-23_NumberOfPassengers.shp"
    st = pyogrio.read_dataframe(p, columns=["S12_001g", "S12_050", "S12_051", "S12_053"], encoding="utf-8")
    c = shapely.centroid(st.geometry.values)
    st["lat"], st["lon"] = shapely.get_y(c), shapely.get_x(c)
    # 2022年: S12_050 重複コード（1=当該路線駅に記載）、S12_051 データ有無（1=データ有）、S12_053 乗降客数（人/日）
    ok = st[(st.S12_050 == 1) & (st.S12_051 == 1)]
    g = st.groupby("S12_001g")[["lat", "lon"]].mean()
    g["passengers"] = ok.groupby("S12_001g").S12_053.sum()
    return g.reset_index(drop=True)


def load_busstops(ksj: Path):
    ex = extract_once(ksj / "busstop" / "P11-22_SHP.zip", ksj / "busstop" / "extracted")
    lat, lon = [], []
    for z in sorted(ex.glob("P11-22_*_GML.zip")):
        for p in shp_in_zip(z):
            g = pyogrio.read_dataframe(p, columns=[])
            lat.append(shapely.get_y(g.geometry.values))
            lon.append(shapely.get_x(g.geometry.values))
    return np.concatenate(lat), np.concatenate(lon)


def load_landprice(ksj: Path):
    p = shp_in_zip(ksj / "landprice" / "L01-23_GML.zip")[0]
    # 2023年版の並び: L01_001 用途区分（000 住宅地, 003 宅地見込地, 005 商業地, 009 工業地, 013 林地）、L01_006 価格（円/m2）、L01_057 容積率（%）
    lp = pyogrio.read_dataframe(p, columns=["L01_001", "L01_006", "L01_057"])
    return pd.DataFrame({"lat": lp.geometry.y.to_numpy(), "lon": lp.geometry.x.to_numpy(),
                         "use": lp.L01_001.astype(str).to_numpy(), "price": lp.L01_006.astype(float).to_numpy(),
                         "far": pd.to_numeric(lp.L01_057, errors="coerce").to_numpy()})


def radius_features(qlat, qlon, plat, plon, radii, weights=None, prefix=""):
    """各点（qlat, qlon）から半径 r 以内にある点の数（weights があれば重みの合計）と、最寄りの点までの距離"""
    tree = cKDTree(meshcode.to_unit_xyz(plat, plon))
    q = meshcode.to_unit_xyz(qlat, qlon)
    out = {}
    d, i = tree.query(q, k=1)
    out[f"{prefix}nearest_m"] = d
    for r in radii:
        nb = tree.query_ball_point(q, r)
        if weights is None:
            out[f"{prefix}n_{r}m"] = np.array([len(x) for x in nb])
        else:
            w = np.nan_to_num(np.asarray(weights, dtype=float))
            out[f"{prefix}sum_{r}m"] = np.array([w[x].sum() for x in nb])
    return pd.DataFrame(out), i


# ---------------------------------------------------------------- 面のデータ
def mesh_squares(keys):
    r, c = keys // 100000, keys % 100000
    lat_s, lon_w = r / 240, 100 + c / 160
    return gpd.GeoDataFrame({"key": keys}, geometry=shapely.box(lon_w, lat_s, lon_w + meshcode.LON500, lat_s + meshcode.LAT500), crs=CRS)


def area_shares(squares, polys, cls_col, value_col=None):
    """メッシュの正方形に対して、ポリゴンの種類ごとの面積の割合（と、value_col の面積加重平均）"""
    polys = polys[polys.geometry.notna()].copy()
    polys["geometry"] = shapely.make_valid(polys.geometry.values)
    cand = gpd.sjoin(squares, polys, how="inner", predicate="intersects")
    sq = squares.set_index("key").geometry
    inter = shapely.intersection(sq.loc[cand.key].values, polys.geometry.loc[cand.index_right].values)
    a = shapely.area(inter) / shapely.area(sq.loc[cand.key].values)
    df = pd.DataFrame({"key": cand.key.to_numpy(), "cls": cand[cls_col].to_numpy(), "a": a})
    share = df.pivot_table(index="key", columns="cls", values="a", aggfunc="sum").fillna(0)
    if value_col is not None:
        v = cand[value_col].to_numpy(dtype=float)
        ok = np.isfinite(v) & (v > 0) & (v < 2000)  # 9999 などは不明の印
        w = pd.DataFrame({"key": df.key[ok], "av": a[ok] * v[ok], "a": a[ok]}).groupby("key").sum()
        share["wavg"] = w.av / w.a
    return share


def open_zoning_municipalities(ksj: Path):
    """用途地域の利用条件（市区町村ごと）から、「オープンデータ公開可」と「資料のある市区町村すべて」を返す"""
    pdf = ksj / "zoning" / "zoning_terms.pdf"
    if not pdf.exists():
        raise SystemExit("data/external/ksj/zoning/zoning_terms.pdf がない（download_ksj.py --only zoning で取る）")
    txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    listed, open_ = set(), set()
    for line in txt.split("\n"):
        m = re.match(r"\s*(\d{5})\s", line)
        if m:
            listed.add(m.group(1))
            if "オープンデータ公開可" in line:
                open_.add(m.group(1))
    return open_, listed


ZONE_GROUP = {1: "low_res", 2: "low_res", 21: "low_res", 3: "mid_res", 4: "mid_res", 5: "res", 6: "res", 7: "res",
              8: "commercial", 9: "commercial", 10: "semi_ind", 11: "industrial", 12: "industrial", 99: "unknown"}


def listed_code(code: str, listed):
    """市区町村コードを、用途地域の利用条件の一覧での表し方にそろえる。
    政令指定都市の区（例: 横浜市中区 14104）は、一覧では市（14100）で載っている。東京都の特別区はそのまま。"""
    if not code.isdigit() or code in listed or code[:2] == "13":
        return code
    num = int(code[2:])
    if 100 < num < 200:
        cands = [c for c in listed if c[:2] == code[:2] and 100 <= int(c[2:]) < num and int(c[2:]) % 10 == 0]
        if cands:
            return max(cands)
    return code


def load_zoning(ksj: Path, open_codes):
    parts = []
    for z in sorted((ksj / "zoning").glob("A29-19_*_GML.zip")):
        # 市区町村ごとの shp だけを使う（都道府県全体の xx000.shp は市区町村コードを持たず、中身が重なる）
        for p in shp_in_zip(z, r".*A29-19_\d{5}\.shp$"):
            if re.search(r"\d{2}000\.shp$", p):
                continue
            g = pyogrio.read_dataframe(p, columns=["A29_001", "A29_004", "A29_007"])
            parts.append(g[g.A29_001.astype(str).str.zfill(5).isin(open_codes)])
    zn = pd.concat(parts, ignore_index=True)
    zn = gpd.GeoDataFrame(zn, geometry="geometry", crs=parts[0].crs).to_crs(CRS)
    zn["grp"] = pd.to_numeric(zn.A29_004, errors="coerce").map(ZONE_GROUP).fillna("unknown")
    zn["far"] = pd.to_numeric(zn.A29_007, errors="coerce")
    return zn


def load_did(ksj: Path):
    p = shp_in_zip(ksj / "did" / "A16-20_GML.zip")[0]
    g = pyogrio.read_dataframe(p, columns=["A16_005", "A16_006"]).to_crs(CRS)
    g["cls"] = "did"
    g["density"] = g.A16_005.astype(float) / g.A16_006.astype(float)
    return g


# ---------------------------------------------------------------- まとめ
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    data = Path(args.data)
    ksj = data / "external" / "ksj"
    out = data / "features"
    out.mkdir(parents=True, exist_ok=True)

    ll = pd.read_csv(data / "mesh500_latlon.csv", dtype={"mesh500": str})
    ev = pd.read_csv(data / "events.csv", dtype={"event_id": str, "mesh500": str})
    mkeys = key_of(*meshcode.mesh500_to_rc(ll.mesh500.astype(np.int64)))
    mlat, mlon = meshcode.rc_center(mkeys // 100000, mkeys % 100000)
    cr, cc = meshcode.mesh500_to_rc(ev.mesh500.astype(np.int64))
    # 事案メッシュの周り 7×7 マス（人口）と 5×5 マス（土地利用）
    near = {k: np.array([key_of(cr + dr, cc + dc) for dr in range(-k, k + 1) for dc in range(-k, k + 1)]) for k in (1, 2, 3)}
    need = np.unique(np.concatenate([mkeys, near[3].ravel()]))

    M = pd.DataFrame({"mesh500": ll.mesh500, "key": mkeys})
    E = pd.DataFrame({"event_id": ev.event_id})

    print("人口", flush=True)
    pop = load_pop(ksj)
    p = pop.reindex(need)
    p["pop2020"] = p.pop2020.fillna(0)
    M["pop2020"] = p.pop2020.reindex(mkeys).to_numpy()
    for c, name in [("a25", "pop_child"), ("b25", "pop_working"), ("c25", "pop_old")]:
        M[f"{name}_share"] = (p[c] / p.p25).reindex(mkeys).to_numpy()
    # 人の住んでいないメッシュは人口のデータになく、市区町村が分からない。周りのメッシュ（近い順）の市区町村で埋める
    shi = pd.Series(p.shicode.reindex(mkeys).to_numpy(), index=mkeys)
    mr, mc = mkeys // 100000, mkeys % 100000
    for k in (1, 2, 3):
        miss = shi.isna().to_numpy()
        if not miss.any():
            break
        ring = [key_of(mr[miss] + dr, mc[miss] + dc) for dr in range(-k, k + 1) for dc in range(-k, k + 1) if max(abs(dr), abs(dc)) == k]
        cand = pd.DataFrame({i: pop.shicode.reindex(r).to_numpy() for i, r in enumerate(ring)})
        shi.iloc[np.flatnonzero(miss)] = cand.mode(axis=1)[0].to_numpy() if len(cand) else np.nan
    M["shicode"] = shi.to_numpy()
    for k, nm in [(1, "3x3"), (2, "5x5"), (3, "7x7")]:
        E[f"pop2020_{nm}"] = p.pop2020.reindex(near[k].ravel()).to_numpy().reshape(near[k].shape).sum(axis=0)
    old = p.c25.reindex(near[2].ravel()).to_numpy().reshape(near[2].shape)
    tot = p.p25.reindex(near[2].ravel()).to_numpy().reshape(near[2].shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        E["pop_old_share_5x5"] = np.where(np.nansum(tot, axis=0) > 0, np.nansum(old, axis=0) / np.nansum(tot, axis=0), np.nan)

    print("土地利用", flush=True)
    lu = load_landuse(ksj, need)
    M = M.join(lu.reindex(mkeys).reset_index(drop=True))
    for c in ["lu_building", "lu_road", "lu_rice", "lu_farm", "lu_forest"]:
        v = lu[c].reindex(near[2].ravel()).to_numpy().reshape(near[2].shape)
        E[f"{c}_5x5"] = np.nanmean(v, axis=0)

    print("駅", flush=True)
    st = load_stations(ksj)
    f, idx = radius_features(mlat, mlon, st.lat.to_numpy(), st.lon.to_numpy(), [1000, 2000], weights=st.passengers.to_numpy(), prefix="st_pass_")
    M["st_nearest_m"] = f.pop("st_pass_nearest_m").to_numpy()
    M["st_nearest_pass"] = st.passengers.to_numpy()[idx]
    for c in f:
        M[c] = f[c].to_numpy()
    f2, _ = radius_features(mlat, mlon, st.lat.to_numpy(), st.lon.to_numpy(), [1000, 2000], prefix="st_")
    M["st_n_1000m"], M["st_n_2000m"] = f2.st_n_1000m.to_numpy(), f2.st_n_2000m.to_numpy()

    print("バス停", flush=True)
    blat, blon = load_busstops(ksj)
    f, _ = radius_features(mlat, mlon, blat, blon, [300, 500, 1000], prefix="bus_")
    for c in f:
        M[c] = f[c].to_numpy()

    print("地価公示", flush=True)
    lp = load_landprice(ksj)
    lp = lp[lp.price > 0]
    tree = cKDTree(meshcode.to_unit_xyz(lp.lat, lp.lon))
    q = meshcode.to_unit_xyz(mlat, mlon)
    d, i = tree.query(q, k=1)
    M["lp_nearest_m"] = d
    M["lp_nearest_logprice"] = np.log(lp.price.to_numpy()[i])
    M["lp_nearest_commercial"] = (lp.use.to_numpy()[i] == "005").astype(int)
    M["lp_nearest_far"] = lp.far.to_numpy()[i]
    logp = np.log(lp.price.to_numpy())
    for r in (1000, 2000):
        nb = tree.query_ball_point(q, r)
        M[f"lp_mean_logprice_{r}m"] = [logp[x].mean() if len(x) else np.nan for x in nb]
    com = lp[lp.use == "005"]
    tc = cKDTree(meshcode.to_unit_xyz(com.lat, com.lon))
    d, i = tc.query(q, k=1)
    M["lp_commercial_nearest_m"] = d
    M["lp_commercial_nearest_logprice"] = np.log(com.price.to_numpy()[i])
    M["lp_commercial_n_1000m"] = [len(x) for x in tc.query_ball_point(q, 1000)]

    print("用途地域", flush=True)
    open_codes, listed = open_zoning_municipalities(ksj)
    zn = load_zoning(ksj, open_codes)
    sq = mesh_squares(np.unique(mkeys))
    zs = area_shares(sq, zn, "grp", "far")
    zcols = {c: f"zn_{c}" for c in zs.columns if c != "wavg"}
    zs = zs.rename(columns=zcols).rename(columns={"wavg": "zn_far_wavg"})
    Z = zs.reindex(mkeys).reset_index(drop=True)
    cls_cols = list(zcols.values())
    for c in cls_cols:
        Z[c] = Z[c].fillna(0)
    # ポリゴンが重なっていて合計が 1 を超えるメッシュは、合計が 1 になるように割る
    tot = Z[cls_cols].sum(axis=1)
    over = tot > 1
    Z.loc[over, cls_cols] = Z.loc[over, cls_cols].div(tot[over], axis=0)
    Z["zn_total"] = Z[cls_cols].sum(axis=1)
    # 市区町村の利用条件が「オープンデータ公開可」でないメッシュは不明（NaN）にする。一覧にない市区町村は用途地域なし（0）
    shi = M.shicode.astype(str).str.zfill(5).map(lambda c: listed_code(c, listed))
    unknown = shi.isin(listed) & ~shi.isin(open_codes)
    print(f"  用途地域を使えないメッシュ（利用条件がオープンデータでない市区町村）: {int(unknown.sum())} / {len(shi)}", flush=True)
    Z.loc[unknown.to_numpy(), :] = np.nan
    M = pd.concat([M, Z], axis=1)

    print("DID", flush=True)
    did = load_did(ksj)
    ds = area_shares(sq, did, "cls")
    M["did_share"] = ds["did"].reindex(mkeys).fillna(0).to_numpy()
    cen = gpd.GeoDataFrame({"key": mkeys}, geometry=gpd.points_from_xy(mlon, mlat), crs=CRS)
    j = gpd.sjoin(cen, did[["density", "geometry"]], how="left", predicate="within")
    M["did_density"] = j.groupby(level=0).density.max().fillna(0).to_numpy()

    M = M.drop(columns=["key"])
    M.to_csv(out / "ksj_mesh.csv", index=False)
    E.to_csv(out / "ksj_event.csv", index=False)
    print(f"メッシュ {len(M)} 行 × {M.shape[1] - 1} 列、事案 {len(E)} 行 × {E.shape[1] - 1} 列を保存", flush=True)
    print("欠けている割合（0 より大きい列）:")
    na = M.isna().mean()
    print(na[na > 0].round(3).to_string())


if __name__ == "__main__":
    main()
