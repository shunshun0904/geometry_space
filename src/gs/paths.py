"""データの置き場所。どれも .gitignore で除外している場所か、リポジトリの外。

GS_DATA_DIR  : 国土数値情報・中間生成物・出力の置き場（既定: <リポジトリ>/data）
GS_COMP_DIR  : コンペの提供データ（既定: リポジトリと同じ階層の geometry_space_data）
               提供データは公開リポジトリに入れないため、リポジトリの外に置く
               （scripts/signate_api.py download で raw/ に取得する）。
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("GS_DATA_DIR", REPO / "data"))
COMP = Path(os.environ.get("GS_COMP_DIR", REPO.parent / "geometry_space_data"))

KSJ_PAGES = DATA / "ksj" / "pages"
KSJ_RAW = DATA / "ksj" / "raw"
KSJ_FEATURES = DATA / "ksj" / "features"
INTERIM = DATA / "interim"
OUTPUTS = DATA / "outputs"
