"""国土数値情報から、2分の1地域メッシュ（9桁）ごとの特徴量を作る。

対象のメッシュ（事案メッシュと周囲8メッシュ）を渡すと、データごとに特徴量の表を返す。
距離や半径は、メッシュの中心からの大円距離で測る。
使うデータと列の意味は、国土数値情報ダウンロードサイトの各データのページで確認したもの。
"""

from __future__ import annotations

import re
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd

from gs import mesh
from gs.features.geo import PointIndex, window_sum
from gs.ksj import read

# ---------------------------------------------------------------------------
# 点のデータの読み込み（緯度経度と使う列だけの DataFrame にする）
# ---------------------------------------------------------------------------


def _with_latlon(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    lat, lon = read.point_latlon(gdf)
    df = pd.DataFrame(gdf.drop(columns="geometry"))
    df["lat"] = lat.to_numpy()
    df["lon"] = lon.to_numpy()
    return df


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def load_stations(years=(2019, 2022, 2023, 2024)) -> pd.DataFrame:
    """駅別乗降客数（S12）。同じ名前で300m以内の駅（グループコード）を1つの駅にまとめる。

    年 y の列: 重複コード S12_{006+4k}、データ有無 S12_{007+4k}、乗降客数 S12_{009+4k}（k = y - 2011）。
    重複コード 1=この路線の駅に記載、2=他路線の駅に記載。データ有無 1=あり。
    """
    gdf = read.read_dataset("S12-2024")
    df = _with_latlon(gdf)
    out = pd.DataFrame(
        {
            "group": df["S12_001g"].astype(str),
            "name": df["S12_001"],
            "inst": _num(df["S12_005"]),
            "lat": df["lat"],
            "lon": df["lon"],
        }
    )
    for y in years:
        k = y - 2011
        dup = _num(df[f"S12_{6 + 4 * k:03d}"])
        has = _num(df[f"S12_{7 + 4 * k:03d}"])
        val = _num(df[f"S12_{9 + 4 * k:03d}"])
        out[f"rid_{y}"] = np.where(dup == 2, 0.0, np.where((dup == 1) & (has == 1), val, np.nan))
    agg = {"lat": "mean", "lon": "mean", "name": "first", "inst": "min"}
    for y in years:
        agg[f"rid_{y}"] = lambda s: s.sum(min_count=1)
    g = out.groupby("group").agg(agg)
    g["n_lines"] = out.groupby("group").size()
    latest = g[f"rid_{years[-1]}"].copy()
    for y in reversed(years[:-1]):
        latest = latest.fillna(g[f"rid_{y}"])
    g["rid"] = latest
    return g.reset_index()


def load_land_prices() -> pd.DataFrame:
    """地価公示（L01、2026年）と都道府県地価調査（L02、2026年）の地点。

    L01: 用途区分 L01_005（000住宅地 003宅地見込地 005商業地 009工業地 013林地）、価格 L01_008（円/m2）、
         容積率 L01_058、用途地域 L01_051、2023〜2026年の価格 L01_102〜L01_105。
    L02: 用途区分 L02_003、価格 L02_006（林地は円/10a のため除く）、容積率 L02_052。
    """
    l1 = _with_latlon(read.read_dataset("L01-2026"))
    a = pd.DataFrame(
        {
            "lat": l1["lat"],
            "lon": l1["lon"],
            "use": l1["L01_005"].astype(str),
            "price": _num(l1["L01_008"]),
            "far": _num(l1["L01_058"]),
            "zone": l1["L01_051"].astype(str),
            "p2023": _num(l1["L01_102"]),
            "p2026": _num(l1["L01_105"]),
            "src": "L01",
        }
    )
    l2 = _with_latlon(read.read_dataset("L02-2026"))
    b = pd.DataFrame(
        {
            "lat": l2["lat"],
            "lon": l2["lon"],
            "use": l2["L02_003"].astype(str),
            "price": _num(l2["L02_006"]),
            "far": _num(l2["L02_052"]),
            "zone": "",
            "p2023": np.nan,
            "p2026": _num(l2["L02_006"]),
            "src": "L02",
        }
    )
    df = pd.concat([a, b], ignore_index=True)
    df = df[~df["use"].isin(["013", "020"]) & (df["price"] > 0)].copy()
    df["logp"] = np.log(df["price"])
    ok = (df["p2023"] > 0) & (df["p2026"] > 0)
    df["growth"] = np.where(ok, np.log(df["p2026"].where(ok) / df["p2023"].where(ok)), np.nan)
    df["is_com"] = (df["use"] == "005").astype(float)
    df["is_ind"] = (df["use"] == "009").astype(float)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 特徴量
# ---------------------------------------------------------------------------


class KsjFeatures:
    def __init__(self, codes):
        self.codes = np.array(sorted({int(c) for c in codes}), dtype=np.int64)
        self.lat, self.lon = mesh.mesh9_center(self.codes)

    def _frame(self, cols: dict) -> pd.DataFrame:
        return pd.DataFrame(cols, index=pd.Index(self.codes, name="mesh"))

    # 人口 -----------------------------------------------------------------
    def population(self) -> pd.DataFrame:
        """500mメッシュ別将来推計人口（R6国政局推計）。人の住むメッシュだけが収録されている。

        PTN_2020: 2020年の人口、PT00_2025/2030: 推計人口、PTA/PTB/PTC_2025: 0-14/15-64/65歳以上。
        SHICODE: 市区町村コード。
        """
        cols = ["MESH_ID", "SHICODE", "PTN_2020", "PT00_2025", "PT00_2030", "PTA_2025", "PTB_2025", "PTC_2025"]
        df = read.read_dataset("mesh500r6", columns=cols, read_geometry=False)
        df["mesh"] = _num(df["MESH_ID"]).astype("int64")
        for c in cols[2:]:
            df[c] = _num(df[c]).fillna(0.0)
        df = df.groupby("mesh").agg({**{c: "sum" for c in cols[2:]}, "SHICODE": "first"})

        out = {}
        p20 = df["PTN_2020"]
        out["pop20"] = p20.reindex(self.codes).fillna(0.0).to_numpy()
        for r in (1, 2, 3, 5, 10):
            out[f"pop20_w{r}"] = window_sum(p20, self.codes, r)
        p25 = window_sum(df["PT00_2025"], self.codes, 1)
        p30 = window_sum(df["PT00_2030"], self.codes, 1)
        out["pop_growth_25_20_w1"] = np.log1p(p25) - np.log1p(out["pop20_w1"])
        out["pop_growth_30_25_w1"] = np.log1p(p30) - np.log1p(p25)
        young = window_sum(df["PTA_2025"], self.codes, 2)
        work = window_sum(df["PTB_2025"], self.codes, 2)
        old = window_sum(df["PTC_2025"], self.codes, 2)
        tot = young + work + old
        with np.errstate(invalid="ignore", divide="ignore"):
            out["age_young_w2"] = np.where(tot > 0, young / tot, np.nan)
            out["age_old_w2"] = np.where(tot > 0, old / tot, np.nan)
        # 人の住まないメッシュは市区町村コードが無いので、近いメッシュから補う
        shi = df["SHICODE"].astype(str).to_dict()
        city = np.array([shi.get(int(c), "") for c in self.codes], dtype=object)
        for r in (1, 2, 3, 5):
            miss = city == ""
            if not miss.any():
                break
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    miss = city == ""
                    if not miss.any():
                        break
                    sh = mesh.mesh9_shift(self.codes[miss], dy, dx)
                    city[miss] = [shi.get(int(c), "") for c in sh]
        out["city_code"] = city
        out["pref_code"] = np.array([c[:2] if c else "" for c in city], dtype=object)
        return self._frame(out)

    # 駅 -------------------------------------------------------------------
    def stations(self) -> pd.DataFrame:
        st = load_stations()
        rid = st["rid"].fillna(0.0).to_numpy()
        idx = PointIndex(st["lat"], st["lon"], rid)
        out = {}
        dist, near = idx.nearest(self.lat, self.lon, k=3)
        out["st_dist1"] = dist[:, 0]
        out["st_dist3_mean"] = dist.mean(axis=1)
        out["st_rid_nearest"] = np.log1p(rid[near[:, 0]])
        for r in (500, 1000, 2000, 5000):
            out[f"st_cnt_{r}"] = idx.count_within(self.lat, self.lon, r)
            out[f"st_rid_sum_{r}"] = np.log1p(idx.agg_within(self.lat, self.lon, r, "sum"))
        out["st_rid_max_2000"] = np.log1p(np.nan_to_num(idx.agg_within(self.lat, self.lon, 2000, "max")))
        # 駅の規模別に最寄りまでの距離
        for th in (10_000, 100_000):
            big = st[st["rid"] >= th]
            bi = PointIndex(big["lat"], big["lon"])
            out[f"st_dist_rid{th // 1000}k"] = bi.nearest(self.lat, self.lon)[0][:, 0]
        # 駅勢の重み付き和（距離で減衰）
        grav = np.zeros(len(self.codes))
        for i, ids in enumerate(idx.within(self.lat, self.lon, 5000)):
            if len(ids):
                d = np.maximum(
                    mesh.haversine_m(self.lat[i], self.lon[i], idx.lat[ids], idx.lon[ids]), 250.0
                )
                grav[i] = np.sum(rid[ids] / d)
        out["st_gravity_5k"] = np.log1p(grav)
        # 乗降客数のコロナ前（2019）からの回復度（2km 圏）
        r19 = PointIndex(st["lat"], st["lon"], st["rid_2019"].fillna(0.0))
        s19 = r19.agg_within(self.lat, self.lon, 2000, "sum")
        s24 = idx.agg_within(self.lat, self.lon, 2000, "sum")
        with np.errstate(invalid="ignore", divide="ignore"):
            out["st_recovery_2000"] = np.where(s19 > 0, np.log1p(s24) - np.log1p(s19), np.nan)
        return self._frame(out)

    # 地価 -----------------------------------------------------------------
    def land_price(self) -> pd.DataFrame:
        lp = load_land_prices()
        out = {}
        allp = PointIndex(lp["lat"], lp["lon"], lp["logp"])
        dist, near = allp.nearest(self.lat, self.lon, k=1)
        out["lp_dist1"] = dist[:, 0]
        out["lp_logp_nearest"] = lp["logp"].to_numpy()[near[:, 0]]
        out["lp_is_com_nearest"] = lp["is_com"].to_numpy()[near[:, 0]]
        for r in (1000, 2000):
            out[f"lp_logp_mean_{r}"] = allp.agg_within(self.lat, self.lon, r, "mean")
            out[f"lp_logp_max_{r}"] = allp.agg_within(self.lat, self.lon, r, "max")
            out[f"lp_cnt_{r}"] = allp.count_within(self.lat, self.lon, r)
        com = lp[lp["is_com"] == 1]
        ci = PointIndex(com["lat"], com["lon"], com["logp"])
        out["lp_com_dist1"] = ci.nearest(self.lat, self.lon)[0][:, 0]
        out["lp_com_logp_max_2000"] = ci.agg_within(self.lat, self.lon, 2000, "max")
        out["lp_com_cnt_1000"] = ci.count_within(self.lat, self.lon, 1000)
        far = lp[lp["far"] > 0]
        fi = PointIndex(far["lat"], far["lon"], far["far"])
        out["lp_far_mean_1000"] = fi.agg_within(self.lat, self.lon, 1000, "mean")
        out["lp_far_max_1000"] = fi.agg_within(self.lat, self.lon, 1000, "max")
        gr = lp[lp["growth"].notna()]
        gi = PointIndex(gr["lat"], gr["lon"], gr["growth"])
        out["lp_growth_mean_2000"] = gi.agg_within(self.lat, self.lon, 2000, "mean")
        # 用途地域（地価公示の地点の用途地域を、近い地点で代用する）
        zone = lp[(lp["src"] == "L01") & (lp["zone"] != "")]
        zi = PointIndex(zone["lat"], zone["lon"])
        zd, zn = zi.nearest(self.lat, self.lon, k=5)
        zz = zone["zone"].to_numpy()[zn]
        out["zone_com_share5"] = np.isin(zz, ["商業", "近商"]).mean(axis=1)
        out["zone_res_share5"] = np.array([[z.endswith(("低専", "中専", "住居")) or z == "田園住" for z in row] for row in zz]).mean(axis=1)
        out["zone_ind_share5"] = np.isin(zz, ["準工", "工業", "工専"]).mean(axis=1)
        out["zone_nearest_dist"] = zd[:, 0]
        return self._frame(out)

    # DID ------------------------------------------------------------------
    def did(self) -> pd.DataFrame:
        """DID 人口集中地区（2020年）。メッシュの中心が DID に入るか、その DID の人口密度。"""
        gdf = read.read_dataset("A16-2020")
        gdf["density"] = _num(gdf["A16_005"]) / _num(gdf["A16_006"])
        pts = gpd.GeoDataFrame(
            {"mesh": self.codes}, geometry=gpd.points_from_xy(self.lon, self.lat), crs=gdf.crs
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            j = gpd.sjoin(pts, gdf[["density", "geometry"]], how="left", predicate="within")
        j = j.groupby("mesh")["density"].max()
        dens = j.reindex(self.codes).to_numpy()
        out = {"did_in": np.isfinite(dens).astype(float), "did_density": np.nan_to_num(dens)}
        # 5×5 のメッシュの中心のうち DID に入る割合
        inside = pd.Series(out["did_in"], index=self.codes)
        block = []
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                block.append(mesh.mesh9_shift(self.codes, dy, dx))
        allc = np.unique(np.concatenate(block))
        missing = np.setdiff1d(allc, self.codes)
        if len(missing):
            mlat, mlon = mesh.mesh9_center(missing)
            mp = gpd.GeoDataFrame({"mesh": missing}, geometry=gpd.points_from_xy(mlon, mlat), crs=gdf.crs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mj = gpd.sjoin(mp, gdf[["geometry"]], how="left", predicate="within")
            extra = mj.groupby("mesh")["index_right"].apply(lambda s: float(s.notna().any()))
            inside = pd.concat([inside, extra])
        out["did_share_w2"] = window_sum(inside, self.codes, 2) / 25.0
        return self._frame(out)

    # バス・高速道路・空港 -----------------------------------------------------
    def transport(self) -> pd.DataFrame:
        out = {}
        bus = _with_latlon(read.read_dataset("P11-2022"))
        route_cols = [c for c in bus.columns if re.fullmatch(r"P11_003_\d+", c)]
        routes = bus[route_cols].apply(lambda s: s.notna() & ~s.astype(str).isin(["", "None", "nan"])).sum(axis=1)
        bi = PointIndex(bus["lat"], bus["lon"], routes.to_numpy())
        out["bus_dist1"] = bi.nearest(self.lat, self.lon)[0][:, 0]
        for r in (300, 1000):
            out[f"bus_cnt_{r}"] = bi.count_within(self.lat, self.lon, r)
            out[f"bus_routes_{r}"] = bi.agg_within(self.lat, self.lon, r, "sum")
        hb = _with_latlon(read.read_dataset("P36-2023"))
        out["hwbus_dist1"] = PointIndex(hb["lat"], hb["lon"]).nearest(self.lat, self.lon)[0][:, 0]

        jn = _with_latlon(read.read_dataset("N06-2025", pattern="Joint"))
        start = _num(jn["N06_013"])
        end = _num(jn["N06_014"])
        kind = _num(jn["N06_019"])
        ic = jn[kind.isin([1, 2]) & (start <= 2026) & (end >= 2026)]
        ii = PointIndex(ic["lat"], ic["lon"])
        out["hw_ic_dist1"] = ii.nearest(self.lat, self.lon)[0][:, 0]
        out["hw_ic_cnt_5000"] = ii.count_within(self.lat, self.lon, 5000)

        ap = _with_latlon(read.read_dataset("C28-2021", pattern="AirportReferencePoint"))
        out["airport_dist1"] = PointIndex(ap["lat"], ap["lon"]).nearest(self.lat, self.lon)[0][:, 0]
        return self._frame(out)

    # 施設 -----------------------------------------------------------------
    def facilities(self) -> pd.DataFrame:
        out = {}

        def add_points(prefix: str, df: pd.DataFrame, radii=(1000,), weight=None):
            if len(df) == 0:
                return
            idx = PointIndex(df["lat"], df["lon"], None if weight is None else df[weight].to_numpy())
            out[f"{prefix}_dist1"] = idx.nearest(self.lat, self.lon)[0][:, 0]
            for r in radii:
                out[f"{prefix}_cnt_{r}"] = idx.count_within(self.lat, self.lon, r)
                if weight is not None:
                    out[f"{prefix}_{weight}_sum_{r}"] = idx.agg_within(self.lat, self.lon, r, "sum")

        med = _with_latlon(read.read_dataset("P04-2020"))
        med["beds"] = _num(med["P04_008"]).fillna(0.0)
        kind = _num(med["P04_001"])
        add_points("hosp", med[kind == 1], radii=(2000,), weight="beds")
        add_points("clinic", med[kind == 2], radii=(500, 1000))

        sch = _with_latlon(read.read_dataset("P29-2023"))
        add_points("school", sch, radii=(1000,))
        uni = sch[sch["P29_004"].astype(str).str.contains("大学") & ~sch["P29_004"].astype(str).str.contains("附属|付属")]
        add_points("univ", uni, radii=(2000,))

        add_points("welfare", _with_latlon(read.read_dataset("P14-2023")), radii=(1000,))

        pub = _with_latlon(read.read_dataset("P05-2022"))
        pk = _num(pub["P05_002"])
        add_points("cityhall", pub[pk == 1], radii=())
        add_points("pubhall", pub[pk.isin([4, 5])], radii=(1000,))

        add_points("culture", _with_latlon(read.read_dataset("P27")), radii=(2000,))
        add_points("post", _with_latlon(read.read_dataset("P30")), radii=(1000,))
        add_points("tourism", _with_latlon(read.read_dataset("P12-2014")), radii=(2000, 5000))
        add_points("michinoeki", _with_latlon(read.read_dataset("P35")), radii=())

        att = _with_latlon(read.read_dataset("P33"))
        ak = _num(att["P33_004"])
        add_points("cinema", att[ak == 1], radii=(2000,))
        add_points("attract", att, radii=(2000,))

        park = _with_latlon(read.read_dataset("P13"))
        park["area"] = _num(park["P13_008"]).fillna(0.0)
        add_points("park", park, radii=(1000,), weight="area")

        add_points("gas", _with_latlon(read.read_dataset("P07-2016")), radii=(1000, 2000))
        return self._frame(out)

    # 宿泊 -----------------------------------------------------------------
    def accommodation(self) -> pd.DataFrame:
        """宿泊容量メッシュ（2010年、3次メッシュ単位）。収容人数 P09_013、施設総数 P09_012。"""
        df = read.read_dataset("P09", read_geometry=False, columns=["P09_001", "P09_012", "P09_013"])
        df["m3"] = _num(df["P09_001"]).astype("int64")
        cap = df.groupby("m3")["P09_013"].apply(lambda s: _num(s).sum())
        cnt = df.groupby("m3")["P09_012"].apply(lambda s: _num(s).sum())
        m3 = mesh.mesh9_to_mesh3(self.codes)
        return self._frame(
            {
                "acc_capacity_m3": np.log1p(cap.reindex(m3).fillna(0.0).to_numpy()),
                "acc_count_m3": cnt.reindex(m3).fillna(0.0).to_numpy(),
            }
        )

    # まとめ ---------------------------------------------------------------
    GROUPS = ("population", "stations", "land_price", "did", "transport", "facilities", "accommodation")

    def build(self, groups=GROUPS, verbose: bool = True) -> pd.DataFrame:
        frames = []
        for g in groups:
            if verbose:
                print(f"  {g} ...", flush=True)
            frames.append(getattr(self, g)())
        return pd.concat(frames, axis=1)
