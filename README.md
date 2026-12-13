# 人流予測（第3回 国土交通省 地理空間情報データチャレンジ）

SIGNATE の「第3回 国土交通省 地理空間情報データチャレンジ」（課題: 人流予測）に参加するためのコードです。

- コンペのページ: https://user.competition.signate.jp/ja/competition/detail/?competition=d97fc46b1b4841a090ce0d042c860e1d
- 開催期間: 2026年11月16日 〜 2027年1月12日 23:55（日本時間）

## このリポジトリの取り扱い

- 開催中に公開しているため、ルールに従ってこのリポジトリの URL をコンペ専用 Slack で共有します。
- 提供データ（ファイルそのもの、その一部、集計値）、予測値、投稿ファイルは置きません。
  参加規約の第4条（秘密保持）と第5条（データファイルの再配布の禁止）の対象です。
  `.gitignore` で `data/` や CSV・ZIP などを除外しています。
- 国土数値情報は国土交通省の配布サイトから各自ダウンロードします。

## 構成

```
src/gs/
  mesh.py            地域メッシュ（JIS X 0410）の計算。1/2 地域メッシュ（9桁・500m）を中心に、
                     緯度経度との変換、隣接メッシュ、100m・250m メッシュからの集約
  metrics.py         評価指標 RMSLE
  paths.py           データの置き場所
  ksj/
    catalog.py       国土数値情報の各データのページから、ダウンロードできるファイルの一覧を作る
    http.py          ダウンロード（再試行つき）
    read.py          ZIP の展開（入れ子の ZIP も）と、シェープファイルの読み込み（文字コードの判定つき）
    features.py      メッシュごとの特徴量（人口、駅、地価、DID、バス・高速道路・空港、施設、宿泊）
  features/geo.py    点データのメッシュ集計、近傍検索（BallTree）、周囲メッシュの合計
scripts/
  ksj_catalog.py         ファイル一覧の作成
  ksj_download.py        条件を指定してダウンロード
  fetch_ksj_national.sh  特徴量に使う全国データをまとめて取得
  build_ksj_features.py  対象メッシュの特徴量を作って保存
  signate_api.py         SIGNATE の API で提供ファイルを取得し、投稿する（公式 CLI と同じ API）
tests/test_mesh.py       メッシュ計算のテスト
```

## 使い方

```bash
pip install -r requirements.txt

# 国土数値情報を取得（data/ksj/raw に保存。合計 約 640MB、展開後 約 10GB）
bash scripts/fetch_ksj_national.sh

# 動作確認（いくつかの地点の周囲 9 メッシュで特徴量を作る）
python scripts/build_ksj_features.py --demo

# 対象メッシュの一覧（1行1コード、または mesh 列を持つ CSV）から特徴量を作る
python scripts/build_ksj_features.py --meshes data/interim/target_meshes.csv

# テスト
python -m pytest
```

提供データは、このリポジトリの外（既定は `../geometry_space_data`、環境変数 `GS_COMP_DIR` で変更可）に置きます。

```bash
python scripts/signate_api.py check      # 認証が通るか
python scripts/signate_api.py download   # 提供ファイルを ../geometry_space_data/raw に保存
```

認証には SIGNATE のログイン用トークンが要ります。公式 CLI（`pip install signate`）の
`signate token -e <メールアドレス>` か `signate google-login` で発行すると `~/.signate/signate.json` に保存され、
このスクリプトはそれか環境変数 `SIGNATE_TOKEN` を読みます。トークンはリポジトリに入れないでください。

## 使っている国土数値情報

| 内容 | データ |
| --- | --- |
| 人口 | 500mメッシュ別将来推計人口データ（R6国政局推計） |
| 交通 | 駅別乗降客数（S12）、鉄道（N02）、高速道路時系列（N06）、バス停留所（P11）、高速バス停留所（P36）、空港（C28） |
| 地価 | 地価公示（L01）、都道府県地価調査（L02） |
| 都市の範囲 | 人口集中地区（A16） |
| 施設 | 医療機関（P04）、学校（P29）、福祉施設（P14）、市町村役場等及び公的集会施設（P05）、文化施設（P27）、郵便局（P30）、観光資源（P12）、道の駅（P35）、集客施設（P33）、都市公園（P13）、燃料給油所（P07） |
| 宿泊 | 宿泊容量メッシュ（P09） |

出典: 国土数値情報（国土交通省）https://nlftp.mlit.go.jp/ksj/
