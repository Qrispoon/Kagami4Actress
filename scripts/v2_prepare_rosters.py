"""将 SWX 全量扫描产出的纯净候选按【头部大牌进正类 + 中长尾进负类】增量扩充为正式采集名单。

核心特性：
- 严格保留已有 configs/v2_positive_additions.csv 与 configs/v2_distractors_roster.csv 的既有编号（不破坏已完成 done.json 缓存）；
- 同时按 person_id 与归一化艺名（去同形字/异体字）双重去重，杜绝 SWX 重复 person_id 同人双入；
- 自动排除 data/roster.csv 主库名单与 MANUAL_EXCLUDE_NAMES（已知马甲/无头像男优）。
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import WORKSPACE, load_roster  # noqa: E402
from v2_discover_rosters import norm_key_strict  # noqa: E402

# 已知需提前剔除的马甲或无头像男优（其余漏网项由后续 R5_05a 多图中心终审兜底）
MANUAL_EXCLUDE_NAMES = {
    "稲場るか",        # 542_莉々はるか 旧艺名
    "神坂ひなの",      # 200_神野ひな 马甲
    "かめじろう",      # 男优（无头像）
    "ラビットけんと",  # 男优（无头像）
    "ひがし",          # 男优（无头像）
    "たむらあゆむ",    # 男优（无头像）
    "つよぽん",        # 男优（无头像）
    "はるく",          # 男优（无头像）
    "ふれんち",        # 男优（无头像）
    "てくの",          # 男优（无头像）
    "ふぁぶる",        # 男优（无头像）
    "ぬらりひょん",    # 男优（无头像）
    "あろは2世",       # 男优（无头像）
    "ひむろっく",      # 男优（无头像）
    "ねず男",          # 男优（无头像）
    "ひぐらし",        # 男优（无头像）
    "しおかわ雲丹",    # 205_大谷双葉 碰撞
    "おたに",          # 男优/素人标签
    "ぷーてゃん",      # 男优/素人标签
    "北こうじ",        # 男优（无头像）
    "くりぼ",          # 男优（无头像）
    "黒井ゆう",        # 男优/共演
    "山本いくお",      # 男优
    "しみけん",
    "花岡じった",
    "桜井ちんたろう",
    "トニー大木",
    "森林原人",
    "沢井亮",
    "黒田悠斗",
    "吉村卓",
    "結城結弦",
    "小田切ジュン",
    "向理来",
    "藍井優太",
    "東惣介",
    "貞松大輔",
    "鮫島",
    "大島丈",
    "田淵正浩",
    "イセドン内村",
    "南佳也",
    "平田つかさ",
    "羽田貴史",
    "沢木和也",
    "タツ",
    "武田大樹",
    "日森一",
    "ナイアガラ翔",
    "マッスル澤野",
    "タイ",
    "ニック",
    "セツネヒデユキ",
    "大沢真司",
    "真琴",
}

EXCLUDED_KEYS = {norm_key_strict(x) for x in MANUAL_EXCLUDE_NAMES}


def safe_folder_name(prefix: str, name_jp: str) -> str:
    clean = re.sub(r'[\\/:*?"<>|\s]+', "", name_jp).strip()
    return f"{prefix}_{clean}"


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    parser = argparse.ArgumentParser(description="增量扩充 V2.1 新增正类与负类护盾名单（保留既有 ID）")
    parser.add_argument("--target-pos", type=int, default=280, help="新增热门正类目标总人数")
    parser.add_argument("--target-neg", type=int, default=850, help="负类护盾目标总人数")
    args = parser.parse_args()

    roster_fields = ["id", "folder", "name_jp", "aliases", "studio_hint", "total_works", "latest_year", "person_id"]
    pos_out = WORKSPACE / "configs" / "v2_positive_additions.csv"
    neg_out = WORKSPACE / "configs" / "v2_distractors_roster.csv"

    existing_pos = load_csv(pos_out)
    existing_neg = load_csv(neg_out)

    # 收集所有已占用 person_id 与归一化艺名键（含主库 + 现有正类 + 现有负类 + 黑名单）
    used_pids: set[str] = set()
    used_name_keys: set[str] = set(EXCLUDED_KEYS)

    for r in load_roster():
        for field in (r.get("name_jp", ""), r.get("aliases", "")):
            for part in re.split(r"[、,/（()）;；|\s]+", field or ""):
                nk = norm_key_strict(part)
                if len(nk) >= 2:
                    used_name_keys.add(nk)

    for r in existing_pos + existing_neg:
        pid = (r.get("person_id") or "").strip()
        if pid:
            used_pids.add(pid)
        nk = norm_key_strict(r.get("name_jp") or "")
        if nk:
            used_name_keys.add(nk)

    pos_raw = load_csv(WORKSPACE / "configs" / "v2_positive_candidates.csv")
    neg_raw = load_csv(WORKSPACE / "configs" / "v2_distractors_candidates.csv")

    fresh_candidates: list[dict[str, Any]] = []
    seen_fresh_pids: set[str] = set()
    seen_fresh_keys: set[str] = set()

    for row in pos_raw + neg_raw:
        pid = (row.get("person_id") or "").strip()
        name_jp = (row.get("name_jp") or "").strip()
        if not pid or not name_jp:
            continue
        nk = norm_key_strict(name_jp)
        if not nk or pid in used_pids or nk in used_name_keys:
            continue
        if pid in seen_fresh_pids or nk in seen_fresh_keys:
            continue
        seen_fresh_pids.add(pid)
        seen_fresh_keys.add(nk)

        total_works = int(row.get("total_works") or 0)
        latest_year = int(row.get("latest_year") or 0)
        major_ratio = float(row.get("major_ratio") or 0.0)
        pop_score = total_works * (1.0 + 0.8 * major_ratio) * (1.2 if latest_year >= 2022 else (1.0 if latest_year >= 2018 else 0.7))
        fresh_candidates.append(
            {
                **row,
                "total_works_int": total_works,
                "latest_year_int": latest_year,
                "major_ratio_f": major_ratio,
                "pop_score": pop_score,
            }
        )

    fresh_candidates.sort(key=lambda x: (-x["pop_score"], -x["total_works_int"]))

    # 计算下一个可用编号
    next_pos_num = max([int(r["id"]) for r in existing_pos if str(r.get("id", "")).isdigit()] or [556]) + 1
    next_neg_num = max([int(str(r.get("id", "D0"))[1:]) for r in existing_neg if str(r.get("id", "")).startswith("D")] or [0]) + 1

    need_pos = max(0, args.target_pos - len(existing_pos))
    need_neg = max(0, args.target_neg - len(existing_neg))

    add_pos = fresh_candidates[:need_pos]
    add_neg = fresh_candidates[need_pos : need_pos + need_neg]

    for r in add_pos:
        rid = f"{next_pos_num:03d}"
        next_pos_num += 1
        existing_pos.append(
            {
                "id": rid,
                "folder": safe_folder_name(rid, r["name_jp"]),
                "name_jp": r["name_jp"],
                "aliases": r.get("aliases", ""),
                "studio_hint": r.get("top_makers", ""),
                "total_works": r["total_works_int"],
                "latest_year": r["latest_year_int"],
                "person_id": r["person_id"],
            }
        )

    for r in add_neg:
        rid = f"D{next_neg_num:03d}"
        next_neg_num += 1
        existing_neg.append(
            {
                "id": rid,
                "folder": safe_folder_name(rid, r["name_jp"]),
                "name_jp": r["name_jp"],
                "aliases": r.get("aliases", ""),
                "studio_hint": r.get("top_makers", ""),
                "total_works": r["total_works_int"],
                "latest_year": r["latest_year_int"],
                "person_id": r["person_id"],
            }
        )

    with pos_out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=roster_fields)
        w.writeheader()
        w.writerows(existing_pos)

    with neg_out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=roster_fields)
        w.writeheader()
        w.writerows(existing_neg)

    print("=" * 64)
    print(f"增量扩充完成！可用新鲜候选池: {len(fresh_candidates)} 位")
    print(f"新增热门正类名单: +{len(add_pos)} 位 -> 合计 {len(existing_pos)} 位 ({pos_out})")
    if add_pos:
        print(f"  本轮新增正类预览: {', '.join(r['name_jp'] for r in add_pos[:15])}")
    print(f"同域负类护盾名单: +{len(add_neg)} 位 -> 合计 {len(existing_neg)} 位 ({neg_out})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
