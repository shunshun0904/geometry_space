"""国土数値情報の特徴量が効くかを、train の 5 分割で測る。

使い方（リポジトリの直下で。先に ksj_features.py を実行しておく）:
    python -I scripts/cv_lgbm.py --data data [--repeats 3] [--sets "提供データだけ,+すべて"]

- 分割は、メッシュを 1 つでも共有する事案をまとめた単位で行う（同じメッシュが学習側と評価側に分かれないように）。
- 採点と同じく、開業後の値が伏せられていない行だけで学習・評価する（RMSLE）。
- 予測は「土台 ＋ 補正」の形。土台は開業前の値（log1p）で、開業前が伏せられた行は、学習側で
  「開業前が伏せられ、開業後は値がある行」の log1p(開業後) の平均。補正を LightGBM で学ぶ。
- 木の本数は、学習側の中からさらに 15% をまとまり単位で取り分けて決め、学習側すべてで学び直す。
- 出力は集計値（RMSLE と特徴量の重要度）だけ。
"""
import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rows import BASE_FEATURES, KSJ_GROUPS, build_rows, event_groups, ksj_columns, ksj_group  # noqa: E402

PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=40, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0, num_threads=4)

FEATURE_SETS = {
    "提供データだけ": [],
    "+人口": ["pop"],
    "+土地利用": ["landuse"],
    "+駅・バス停": ["station", "bus"],
    "+地価公示": ["landprice"],
    "+用途地域・DID": ["zoning", "did"],
    "+すべて": list(KSJ_GROUPS),
}

# 数を絞った組み合わせ（列名で指定）
CURATED = {
    "+厳選（事案の周り）": ["evt__pop2020_3x3", "evt__pop2020_5x5", "evt__pop2020_7x7", "evt__lu_building_5x5", "evt__lu_road_5x5",
                    "ctr__bus_n_500m", "ctr__st_nearest_m", "ctr__st_pass_sum_1000m", "ctr__lp_mean_logprice_1000m",
                    "ctr__zn_commercial", "ctr__did_share"],
    "+厳選（各メッシュ）": ["own__pop2020", "own__lu_building", "own__lu_road", "own__bus_n_500m", "own__st_nearest_m",
                    "own__lp_mean_logprice_1000m", "own__zn_commercial", "own__did_share"],
}
CURATED["+厳選（両方）"] = CURATED["+厳選（事案の周り）"] + CURATED["+厳選（各メッシュ）"]


def feature_columns(df, name):
    if name in CURATED:
        return BASE_FEATURES + CURATED[name]
    return BASE_FEATURES + ksj_columns(df, FEATURE_SETS[name])


def rmsle_log(y_log, p_log):
    return float(np.sqrt(np.mean((p_log - y_log) ** 2)))


def make_folds(groups: pd.Series, k: int, seed: int):
    """まとまりを、行数がそろうように k 個に分ける"""
    size = groups.value_counts()
    rng = np.random.default_rng(seed)
    g = size.index.to_numpy().copy()
    rng.shuffle(g)
    g = sorted(g, key=lambda x: -size[x])  # 安定ソートなので、同じ大きさの中では順番がランダム
    load, assign = np.zeros(k), {}
    for x in g:
        f = int(np.argmin(load))
        assign[x] = f
        load[f] += size[x]
    return groups.map(assign).to_numpy()


def base_value(df, tr):
    ref = df[tr & (df.pre_sup == 1).to_numpy()]
    k = float(np.log1p(ref.post).mean())
    return df.pre_log.fillna(k).to_numpy()


def baseline_d(df, tr):
    """基準 D: 開業前 ×（中心/周り×平日/休日、中心は業種×平日/休日）の倍率の中央値。開業前が伏せられた行は定数"""
    t = df[tr & df.pre_log.notna().to_numpy()]
    lr = np.log1p(t.post) - t.pre_log
    mb = lr.groupby([t.is_center, t.day_type]).median()
    mc = lr[t.is_center == 1].groupby([t.day_type[t.is_center == 1], t.genre[t.is_center == 1]]).median()
    adj_b = mb.reindex(pd.MultiIndex.from_arrays([df.is_center, df.day_type])).to_numpy()
    adj_c = mc.reindex(pd.MultiIndex.from_arrays([df.day_type, df.genre])).to_numpy()
    adj = np.where((df.is_center == 1) & ~np.isnan(adj_c), adj_c, adj_b)
    base = base_value(df, tr)
    return np.where(df.pre_log.notna(), base + adj, base)


def fit_predict(df, feats, tr, va, groups, seed):
    y = np.log1p(df.post.to_numpy())
    base = base_value(df, tr)
    r = y - base
    X = df[feats]
    # 木の本数を決めるための取り分け（学習側の 15%、まとまり単位）
    rng = np.random.default_rng(seed)
    gtr = np.unique(groups[tr])
    es_g = set(rng.choice(gtr, size=max(1, int(len(gtr) * 0.15)), replace=False))
    es = tr & np.isin(groups, list(es_g))
    fit = tr & ~es
    params = dict(PARAMS, seed=seed)
    d_fit = lgb.Dataset(X[fit], r[fit])
    d_es = lgb.Dataset(X[es], r[es], reference=d_fit)
    bst = lgb.train(params, d_fit, num_boost_round=5000, valid_sets=[d_es], callbacks=[lgb.early_stopping(200, verbose=False)])
    n = max(50, bst.best_iteration)
    bst = lgb.train(params, lgb.Dataset(X[tr], r[tr]), num_boost_round=n)
    return base[va] + bst.predict(X[va]), pd.Series(bst.feature_importance("gain"), index=feats), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--sets", default="", help="比べる組み合わせの名前（カンマ区切り）。省くとすべて")
    args = ap.parse_args()
    names = [s for s in args.sets.split(",") if s] or [*FEATURE_SETS, *CURATED]

    df = build_rows(Path(args.data))
    df = df[df.split == "train"]
    gmap = dict(zip(df.event_id, event_groups(df)))  # まとまりは、伏せられた行も含めた 9 メッシュで作る
    df = df[df.post_sup == 0].reset_index(drop=True)
    groups = df.event_id.map(gmap).to_numpy()
    y = np.log1p(df.post.to_numpy())
    print(f"評価する行: {len(df)}（事案 {df.event_id.nunique()}、メッシュを共有してつながったまとまり {len(set(groups))}）")
    ksj_all = ksj_columns(df)
    print(f"特徴量: 提供データ {len(BASE_FEATURES)} 個、国土数値情報 {len(ksj_all)} 個")

    seg = {"全体": np.ones(len(df), bool), "中心": (df.is_center == 1).to_numpy(), "周り": (df.is_center == 0).to_numpy(),
           "開業前が伏せ": (df.pre_sup == 1).to_numpy()}
    results = {}
    imps = []
    rounds = {}
    for rep in range(args.repeats):
        fold = make_folds(pd.Series(groups), args.folds, seed=rep)
        pred = {name: np.full(len(df), np.nan) for name in ["基準 D", *names]}
        for f in range(args.folds):
            tr, va = fold != f, fold == f
            pred["基準 D"][va] = baseline_d(df, tr)[va]
            for name in names:
                feats = feature_columns(df, name)
                p, imp, n = fit_predict(df, feats, tr, va, groups, seed=rep * 100 + f)
                pred[name][va] = p
                rounds.setdefault(name, []).append(n)
                if name == "+すべて":
                    imps.append(imp)
        for name, p in pred.items():
            for s, m in seg.items():
                results.setdefault((name, s), []).append(rmsle_log(y[m], p[m]))
        print(f"  繰り返し {rep + 1}/{args.repeats} 済み", flush=True)

    rows = []
    for name in ["基準 D", *names]:
        r = {"モデル": name}
        for s in seg:
            v = np.array(results[(name, s)])
            r[s] = f"{v.mean():.4f} ± {v.std():.4f}"
        r["木の本数（中央値）"] = int(np.median(rounds[name])) if name in rounds else "-"
        rows.append(r)
    pd.set_option("display.width", 200)
    print(f"\nRMSLE（{args.folds} 分割 × {args.repeats} 回の平均 ± 標準偏差）。行数: 全体 {seg['全体'].sum()}、中心 {seg['中心'].sum()}、周り {seg['周り'].sum()}、開業前が伏せ {seg['開業前が伏せ'].sum()}")
    print(pd.DataFrame(rows).to_string(index=False))

    if not imps:
        return
    imp = pd.concat(imps, axis=1).mean(axis=1)
    imp = imp / imp.sum()
    grp = imp.groupby(lambda c: ksj_group(c) or "提供データ").sum().sort_values(ascending=False)
    print("\n「+すべて」の重要度（gain の割合）: データの種類ごと")
    print(grp.round(3).to_string())
    print("\n重要度の上位 25")
    print(imp.sort_values(ascending=False).head(25).round(4).to_string())


if __name__ == "__main__":
    main()
