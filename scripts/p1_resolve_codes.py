"""Phase 1 零 Token 本地番号自动查主演脚本。

按本地影片提取的唯一番号，依次通过本地路径提示、av-wiki.net 与 mgstage.com
查询主演日文名，并与 data/roster.csv 自动对齐写入 data/local_video_map.csv。
"""

from __future__ import annotations

import argparse
import csv
import html
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import (  # noqa: E402
    WORKSPACE,
    extract_video_code,
    infer_hint_teacher,
    load_project_config,
    load_roster,
)
from p1_extract_candidates import discover_videos  # noqa: E402

VIDEO_MAP_CSV = WORKSPACE / "data" / "local_video_map.csv"

_POST_META_RE = re.compile(r'<ul\s+class="post-meta[^"]*"[^>]*>(.*?)</ul\s*>', re.S | re.I)
_ACTRESS_LINK_RE = re.compile(r'<li\s+class="actress-name"[^>]*>.*?<a[^>]*>([^<]+)</a>', re.S | re.I)
_CODE_TOKEN_RE = re.compile(r'([a-z]{2,6})[-_]?0*(\d{2,5})', re.I)
_MGS_ACTOR_BLOCK_RE = re.compile(r"出演：</th>\s*<td[^>]*>(.*?)</td>", re.S)
_A_TEXT_RE = re.compile(r">([^<]+)</a>")

_thread_local = threading.local()


def _normalize_name(name: str) -> str:
    return re.sub(r"[\s\u3000・･]+", "", html.unescape(name)).strip()


def _normalize_code_key(code: str) -> str:
    m = _CODE_TOKEN_RE.search(code)
    if not m:
        return code.upper().replace("-", "")
    return f"{m.group(1).upper()}{int(m.group(2)):d}"


def build_name_index(roster_rows: list[dict[str, str]]) -> dict[str, str]:
    """将 roster.csv 的日文原名与所有别名归一化映射到标准目录名。"""
    index: dict[str, str] = {}
    for row in roster_rows:
        folder = row["folder"]
        candidates = [row.get("name_jp", "")]
        if row.get("aliases"):
            candidates.extend(re.split(r"[、,/（()）\s]+", row["aliases"]))
        for name in candidates:
            norm = _normalize_name(name)
            if len(norm) >= 2 and norm not in index:
                index[norm] = folder
    return index


def _get_session() -> requests.Session:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                ),
                "Accept-Language": "ja,zh-CN;q=0.9,en;q=0.8",
            }
        )
        _thread_local.session = sess
    return sess


def _query_avwiki(code: str) -> list[str]:
    sess = _get_session()
    target_key = _normalize_code_key(code)
    try:
        resp = sess.get("https://av-wiki.net/", params={"s": code}, timeout=12)
        if resp.status_code != 200:
            return []
        for block in _POST_META_RE.findall(resp.text):
            block_keys = {_normalize_code_key(f"{m[0]}{m[1]}") for m in _CODE_TOKEN_RE.findall(block)}
            if target_key not in block_keys:
                continue
            actors = []
            for raw in _ACTRESS_LINK_RE.findall(block):
                cleaned = html.unescape(raw).strip()
                if cleaned and cleaned not in actors:
                    actors.append(cleaned)
            if actors:
                return actors
    except Exception:
        return []
    return []


def _query_mgstage(code: str) -> list[str]:
    sess = _get_session()
    try:
        resp = sess.get(
            f"https://www.mgstage.com/product/product_detail/{code}/",
            cookies={"adc": "1"},
            timeout=12,
        )
        if resp.status_code != 200:
            return []
        m = _MGS_ACTOR_BLOCK_RE.search(resp.text)
        if not m:
            return []
        actors = []
        for raw in _A_TEXT_RE.findall(m.group(1)):
            cleaned = html.unescape(raw).strip()
            if cleaned and "他" not in cleaned and cleaned not in actors:
                actors.append(cleaned)
        return actors
    except Exception:
        return []


def resolve_single_code(
    code: str,
    sample_path: Path,
    roster_rows: list[dict[str, str]],
    name_index: dict[str, str],
) -> dict[str, str]:
    """解析单个番号的主演并匹配至 roster.csv 或 _unknown。"""
    hint = infer_hint_teacher(sample_path, roster_rows)
    if hint:
        return {
            "code": code,
            "teacher_folder": hint,
            "raw_actresses": hint.split("_", 1)[-1],
            "in_roster": "true",
            "source": "path_hint",
        }

    if code.startswith("FC2-"):
        return {
            "code": code,
            "teacher_folder": "",
            "raw_actresses": "",
            "in_roster": "fc2",
            "source": "fc2_skip",
        }

    time.sleep(0.15)
    source = ""
    raw_actresses = _query_avwiki(code)
    if raw_actresses:
        source = "av-wiki"
    else:
        time.sleep(0.15)
        raw_actresses = _query_mgstage(code)
        if raw_actresses:
            source = "mgstage"

    if not raw_actresses:
        return {
            "code": code,
            "teacher_folder": "",
            "raw_actresses": "",
            "in_roster": "not_found",
            "source": "none",
        }

    matched: list[str] = []
    for actor in raw_actresses:
        folder = name_index.get(_normalize_name(actor))
        if folder and folder not in matched:
            matched.append(folder)

    if len(matched) == 1:
        teacher_folder = matched[0]
        in_roster = "true"
    elif len(matched) > 1:
        teacher_folder = ""
        in_roster = "multi"
    else:
        teacher_folder = "_unknown"
        in_roster = "false"

    return {
        "code": code,
        "teacher_folder": teacher_folder,
        "raw_actresses": " / ".join(raw_actresses),
        "in_roster": in_roster,
        "source": source,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="零 Token 自动查询本地影片番号主演并写入 local_video_map.csv")
    parser.add_argument("--workers", type=int, default=4, help="并发查询线程数")
    args = parser.parse_args()

    cfg = load_project_config()
    video_root = Path(cfg["paths"]["local_video_dir"])
    roster_rows = load_roster()
    name_index = build_name_index(roster_rows)

    all_videos = discover_videos(video_root)
    code_to_sample: dict[str, Path] = {}
    for vp in all_videos:
        c = extract_video_code(vp)
        if c not in code_to_sample:
            code_to_sample[c] = vp

    print(f"扫描本地正片 {len(all_videos)} 部 -> 提取唯一番号 {len(code_to_sample)} 个，开始自动解析主演...")

    results: dict[str, dict[str, str]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(resolve_single_code, code, path, roster_rows, name_index): code
            for code, path in code_to_sample.items()
        }
        done_cnt = 0
        for fut in as_completed(futs):
            row = fut.result()
            results[row["code"]] = row
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(futs):
                print(f"  进度: {done_cnt}/{len(futs)}")

    VIDEO_MAP_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["code", "teacher_folder", "raw_actresses", "in_roster", "source"]
    with VIDEO_MAP_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for code in sorted(results):
            writer.writerow(results[code])

    status_cnt = Counter(r["in_roster"] for r in results.values())
    source_cnt = Counter(r["source"] for r in results.values())
    covered_teachers = {r["teacher_folder"] for r in results.values() if r["in_roster"] == "true" and r["teacher_folder"]}
    unknown_actors = {r["raw_actresses"] for r in results.values() if r["in_roster"] == "false" and r["raw_actresses"]}

    print("=" * 64)
    print(f"番号解析完成！结果已保存至: {VIDEO_MAP_CSV}")
    print(f"状态分布: {dict(status_cnt)}")
    print(f"数据源分布: {dict(source_cnt)}")
    print(f"命中 roster 名单: {status_cnt['true']} 个番号（覆盖 {len(covered_teachers)} 位不重复老师）")
    print(f"名单外 _unknown: {status_cnt['false']} 个番号（涉及 {len(unknown_actors)} 位不重复演员）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
