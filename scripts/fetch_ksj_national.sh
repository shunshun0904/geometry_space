#!/usr/bin/env bash
# 特徴量に使う国土数値情報のうち、全国ファイル（または都道府県別で小さいもの）をまとめて取得する。
# 1次メッシュ単位で大きいもの（土地利用細分メッシュなど）は、事案の場所が分かってから
# 必要な範囲だけ取得する。
set -u
cd "$(dirname "$0")/.."
dl() { python3 scripts/ksj_download.py "$@" || echo "失敗: $*"; }

python3 scripts/ksj_catalog.py --all-default > /dev/null

# 人口（2020年国勢調査に基づく 500m メッシュ人口と将来推計）
dl mesh500r6 --region 全国 --fmt シェープ
# 交通
dl S12-2024 --region 全国 --latest      # 駅別乗降客数
dl N02-2025 --region 全国 --latest      # 鉄道（路線・駅）
dl N06-2025 --region 全国 --latest      # 高速道路時系列（IC など）
dl P11-2022 --region 全国 --fmt シェープ  # バス停留所
dl P36-2023 --region 全国 --fmt シェープ  # 高速バス停留所
dl C28-2021 --region 全国 --latest      # 空港
# 地価
dl L01-2026 --region 全国 --latest      # 地価公示
dl L02-2026 --region 全国 --latest      # 都道府県地価調査
# 都市の範囲
dl A16-2020 --region 全国 --latest      # DID 人口集中地区
# 施設
dl P04-2020 --region 全国 --year 2020   # 医療機関
dl P29-2023 --region 全国 --latest      # 学校
dl P14-2023 --region 全国 --latest      # 福祉施設
dl P05-2022 --region 全国 --latest      # 市町村役場等及び公的集会施設
dl P27 --region 全国 --latest           # 文化施設
dl P30 --region 全国 --latest           # 郵便局
dl P12-2014 --region 全国 --year 2014   # 観光資源
dl P35 --region 全国 --latest           # 道の駅
dl P33 --latest --exclude-national      # 集客施設（都道府県別）
dl P13 --latest --exclude-national      # 都市公園（都道府県別）
dl P07-2016 --latest --exclude-national # 燃料給油所（都道府県別）
# メッシュ単位（1次メッシュ別だが小さい）
dl N04 --latest --exclude-national      # 道路密度・道路延長メッシュ
dl P09 --latest --exclude-national      # 宿泊容量メッシュ
echo "完了"
