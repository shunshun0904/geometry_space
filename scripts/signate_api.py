"""SIGNATE のコンペ用 API で、提供ファイルの一覧の表示、ダウンロード、投稿を行う。

公式の SIGNATE CLI（pip install signate）と同じ API を使う。認証も CLI と同じで、
ログイン用トークン（JWT）を Cookie `cloud_user` として送る。トークンは次の順で探す。

  1. 環境変数 SIGNATE_TOKEN
  2. ~/.signate/signate.json（`signate token` や `signate google-login` で作られるファイル）

どちらも無いときは Cookie を付けずに送る。実行環境のプロキシが Cookie を付ける設定の
ときのため。トークンの値は画面にもログにも出さない。

提供データは公開リポジトリの外（gs.paths.COMP、既定は ../geometry_space_data）の raw/ に保存する。

例:
    python scripts/signate_api.py check
    python scripts/signate_api.py list
    python scripts/signate_api.py download
    python scripts/signate_api.py submit outputs/submit.csv --memo "baseline"         # 確認だけ
    python scripts/signate_api.py submit outputs/submit.csv --memo "baseline" --yes   # 実際に投稿
"""

from __future__ import annotations

import argparse
import mimetypes
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gs import paths  # noqa: E402

API = "https://api.competition.signate.jp/api"
COMPETITION_KEY = "d97fc46b1b4841a090ce0d042c860e1d"
TASK_KEY = "3f8360dfd6dc4f6685857b127a4452b3"
USER_AGENT = "signate-cli"
TIMEOUT = (10, 3600)


def _token() -> str | None:
    tok = os.environ.get("SIGNATE_TOKEN", "").strip()
    if tok:
        return tok
    f = Path.home() / ".signate" / "signate.json"
    if f.exists():
        return f.read_text().strip() or None
    return None


def _api_session() -> requests.Session:
    """SIGNATE の API 用。Cookie は API のホストにだけ付ける（署名付き URL には付けない）。"""
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    tok = _token()
    if tok:
        s.cookies.set("cloud_user", tok, domain="api.competition.signate.jp", path="/")
    return s


def _explain(resp: requests.Response) -> str:
    if resp.status_code == 401:
        return "401: トークンがない、または期限切れ。トークンを発行し直して登録してください。"
    if resp.status_code == 404:
        return "404: コンペにまだ参加していない可能性。ブラウザで参加手続き（規約への同意など）をしてください。"
    return f"{resp.status_code}: {resp.text[:300]}"


def _check(resp: requests.Response) -> requests.Response:
    if not resp.ok:
        sys.exit(_explain(resp))
    return resp


def file_list(s: requests.Session) -> list[dict]:
    r = _check(s.get(f"{API}/dataset/{TASK_KEY}", timeout=TIMEOUT))
    return r.json()["public_file_list"]


def cmd_check(args) -> None:
    src = "環境変数" if os.environ.get("SIGNATE_TOKEN") else (
        "~/.signate/signate.json" if _token() else "なし（プロキシが付ける場合のみ通る）")
    print(f"トークンの出どころ: {src}")
    s = _api_session()
    r = s.get(f"{API}/dataset/{TASK_KEY}", timeout=TIMEOUT)
    print("OK: 提供ファイルの一覧を取得できました" if r.ok else _explain(r))


def cmd_list(args) -> None:
    for f in file_list(_api_session()):
        size = f.get("file_size") or 0
        print(f"{f['file_name']:<40} {size / 1e6:>10.2f} MB  {f.get('title', '')}")


def cmd_download(args) -> None:
    s = _api_session()
    out = Path(args.out) if args.out else paths.COMP / "raw"
    out.mkdir(parents=True, exist_ok=True)
    files = file_list(s)
    if args.name:
        files = [f for f in files if args.name in f["file_name"]]
    for f in files:
        dest = out / f["file_name"]
        if dest.exists() and dest.stat().st_size == f.get("file_size") and not args.force:
            print(f"取得済み: {dest.name}")
            continue
        r = _check(s.post(f"{API}/dataset/auth", json={"public_key": TASK_KEY, "file_name": f["file_name"]},
                          timeout=TIMEOUT))
        url = r.json()["url"]
        # 署名付き URL には Cookie を付けない
        with requests.get(url, stream=True, timeout=TIMEOUT, headers={"User-Agent": USER_AGENT}) as g:
            g.raise_for_status()
            part = dest.with_suffix(dest.suffix + ".part")
            n = 0
            with open(part, "wb") as fp:
                for chunk in g.iter_content(chunk_size=1 << 20):
                    fp.write(chunk)
                    n += len(chunk)
            part.replace(dest)
        print(f"保存: {dest}（{n / 1e6:.2f} MB）")


def cmd_submit(args) -> None:
    path = Path(args.path)
    if not path.exists():
        sys.exit(f"ファイルがありません: {path}")
    print(f"投稿するファイル: {path}（{path.stat().st_size / 1e6:.2f} MB）、メモ: {args.memo!r}")
    if not args.yes:
        print("確認だけ行いました。実際に投稿するときは --yes を付けてください。")
        return
    s = _api_session()
    r = _check(s.post(f"{API}/submission/auth", json={"public_key": TASK_KEY, "file_name": path.name},
                      timeout=TIMEOUT))
    auth = r.json()
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    with open(path, "rb") as fp:
        up = requests.put(auth["url"], data=fp, timeout=TIMEOUT,
                          headers={"Content-Type": mime, "Content-Length": str(path.stat().st_size),
                                   "User-Agent": USER_AGENT})
    up.raise_for_status()
    _check(s.post(f"{API}/submission", json={"public_key": TASK_KEY, "submission_public_key": auth["public_key"],
                                             "file_name": path.name, "memo": args.memo}, timeout=TIMEOUT))
    print("投稿しました。")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="認証が通るか確かめる").set_defaults(func=cmd_check)
    sub.add_parser("list", help="提供ファイルの一覧").set_defaults(func=cmd_list)
    p = sub.add_parser("download", help="提供ファイルをダウンロード")
    p.add_argument("--out", help="保存先（既定: gs.paths.COMP/raw）")
    p.add_argument("--name", help="ファイル名に含まれる文字で絞り込む")
    p.add_argument("--force", action="store_true", help="取得済みでも取り直す")
    p.set_defaults(func=cmd_download)
    p = sub.add_parser("submit", help="投稿（--yes を付けたときだけ実際に送る）")
    p.add_argument("path")
    p.add_argument("--memo", default="")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(func=cmd_submit)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
