"""予測する行（事案 × メッシュ × 平日/休日）と、その特徴量をつくる。

提供データだけから作る特徴量と、ksj_features.py が作った国土数値情報の特徴量をつなぐ。
train の事案も test の事案も同じように作る（開業後の値は train だけにある）。
"""
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["event_id", "mesh500", "dx", "dy", "day_type"]

# 国土数値情報の特徴量を、データの種類ごとにまとめる（列名の先頭で見分ける）
KSJ_GROUPS = {
    "pop": ("pop",),
    "landuse": ("lu_",),
    "station": ("st_",),
    "bus": ("bus_",),
    "landprice": ("lp_",),
    "zoning": ("zn_",),
    "did": ("did_",),
}


def ksj_group(col: str):
    name = col.split("__", 1)[-1]
    for g, prefixes in KSJ_GROUPS.items():
        if name.startswith(prefixes):
            return g
    return None


def build_rows(data: Path, with_ksj=True):
    data = Path(data)
    ev = pd.read_csv(data / "events.csv", dtype={"event_id": str, "mesh500": str, "pref_code": str, "open_month": str, "genre": str, "split": str})
    vi = pd.read_csv(data / "visitors.csv", dtype={"event_id": str, "mesh500": str, "period": str, "day_type": str})

    pre = vi[vi.period == "pre"][KEY + ["visit", "suppressed"]].rename(columns={"visit": "pre", "suppressed": "pre_sup"})
    post = vi[vi.period == "post"][KEY + ["visit", "suppressed"]].rename(columns={"visit": "post", "suppressed": "post_sup"})
    df = pre.merge(post, on=KEY, how="left", validate="one_to_one")
    df = df.merge(ev.rename(columns={"mesh500": "center_mesh"}), on="event_id", validate="many_to_one")

    # 提供データだけから作る特徴量
    df["is_center"] = ((df.dx == 0) & (df.dy == 0)).astype(int)
    df["dist"] = np.sqrt(df.dx ** 2 + df.dy ** 2)
    df["holiday"] = (df.day_type == "holiday").astype(int)
    y, m = df.open_month.str[:4].astype(int), df.open_month.str[5:7].astype(int)
    t = y * 12 + m
    df["open_t"] = t - t.min()  # いちばん早い開業月からの月数
    df["open_m"] = m
    df["genre_c"] = pd.Categorical(df.genre)
    df["pref_c"] = pd.Categorical(df.pref_code)
    df["pre_log"] = np.log1p(df.pre)  # 伏せられた行は NaN
    other = df.pivot_table(index=["event_id", "mesh500"], columns="day_type", values="pre_log")
    other = other.rename(columns={"holiday": "weekday", "weekday": "holiday"})  # 反対の曜日区分の値
    df["pre_log_other"] = [other.at[(e, mm), d] if (e, mm) in other.index else np.nan for e, mm, d in zip(df.event_id, df.mesh500, df.day_type)]
    cen = df[df.is_center == 1].set_index(["event_id", "day_type"]).pre_log
    df["center_pre_log"] = cen.reindex(pd.MultiIndex.from_arrays([df.event_id, df.day_type])).to_numpy()
    g = df.groupby(["event_id", "day_type"])
    df["mean9_pre_log"] = g.pre_log.transform("mean")
    df["nsup9"] = g.pre_sup.transform("sum")
    around = df[df.is_center == 0].groupby(["event_id", "day_type"]).pre_log.mean()
    df["around_pre_log"] = around.reindex(pd.MultiIndex.from_arrays([df.event_id, df.day_type])).to_numpy()
    df["rel_center"] = df.pre_log - df.center_pre_log

    if with_ksj:
        fm = pd.read_csv(data / "features" / "ksj_mesh.csv", dtype={"mesh500": str, "shicode": str}).drop(columns=["shicode", "lu_cells"])
        fe = pd.read_csv(data / "features" / "ksj_event.csv", dtype={"event_id": str})
        own = fm.add_prefix("own__").rename(columns={"own__mesh500": "mesh500"})
        cen = fm.add_prefix("ctr__").rename(columns={"ctr__mesh500": "center_mesh"})
        df = df.merge(own, on="mesh500", how="left", validate="many_to_one")
        df = df.merge(cen, on="center_mesh", how="left", validate="many_to_one")
        df = df.merge(fe.add_prefix("evt__").rename(columns={"evt__event_id": "event_id"}), on="event_id", how="left", validate="many_to_one")
    return df


BASE_FEATURES = ["is_center", "dx", "dy", "dist", "holiday", "open_t", "open_m", "genre_c", "pref_c", "pre_log", "pre_sup",
                 "pre_log_other", "center_pre_log", "mean9_pre_log", "nsup9", "around_pre_log", "rel_center"]


def ksj_columns(df, groups=None):
    cols = [c for c in df.columns if c.startswith(("own__", "ctr__", "evt__"))]
    if groups is None:
        return cols
    return [c for c in cols if ksj_group(c) in groups]


def event_groups(df):
    """メッシュを 1 つでも共有する事案をつないだまとまり（union-find）。分割はこのまとまり単位で行う"""
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first = {}
    for e, mm in df[["event_id", "mesh500"]].drop_duplicates().itertuples(index=False):
        find(e)
        if mm in first:
            ra, rb = find(e), find(first[mm])
            if ra != rb:
                parent[ra] = rb
        else:
            first[mm] = e
    return df.event_id.map(lambda e: find(e))
