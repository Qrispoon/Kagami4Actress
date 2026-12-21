"""确定性生成《地狱考卷 v2 · 精简完全体》Track A 100 位狙击目标清单。"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import p1_common  # noqa: E402

WORKSPACE = p1_common.WORKSPACE

UNKNOWN_HARD_NAMES: list[str] = [
    "堀北わん",
    "君島みお",
    "阿部乃みく",
    "大浦真奈美",
    "深田結梨",
    "水戸かな",
    "愛弓りょう",
    "舞原聖",
    "椿りか",
    "穂高結花",
    "川上奈々美",
    "星野ナミ",
    "紺野ひかる",
    "奏音かのん",
    "佐藤ののか",
    "皇ゆず",
    "有岡みう",
    "若宮はずき",
    "宝田もなみ",
    "水原みその",
    "稲場るか",
    "桐谷まつり",
    "優梨まいな",
    "高瀬りな",
    "工藤ゆら",
]

UNKNOWN_HARD_BACKUP_NAMES: list[str] = [
    "百永さりな",
    "向井藍",
    "希志あいの",
    "竹田ゆめ",
    "初美沙希",
    "上原瑞穂",
    "美雪ありす",
    "立花はるみ",
    "羽月希",
    "川上ゆう",
]

HARD_VIDEO_PRIORITY: list[str] = [
    "064_桃乃木かな",
    "100_深田えいみ",
    "299_希島あいり",
    "072_石川澪",
    "065_河北彩伽",
    "066_三上悠亜",
    "092_新ありな",
    "093_涼森れむ",
    "035_七沢みあ",
    "016_西宮ゆめ",
    "033_楓カレン",
    "096_相沢みなみ",
]

PILOT_TARGET_IDS: list[str] = [
    "207_巴ひかり",
    "368_鈴音まゆ",
    "068_水卜さくら",
    "023_早瀬すみれ",
    "UNK_堀北わん",
]


def _split_aliases(raw: str) -> list[str]:
    if not raw:
        return []
    return [tok.strip() for tok in re.split(r"[、,/（）()\s]+", raw) if tok.strip()]


def main() -> int:
    cfg = p1_common.load_project_config()
    clean_root = WORKSPACE / cfg["paths"]["raw_faces_clean_dir"]
    roster_path = WORKSPACE / cfg["paths"]["roster_csv"]
    cache_npy = WORKSPACE / "experiments" / "cache" / "gallery_adaface_ir101_model_tta0.npy"

    if not cache_npy.exists():
        raise FileNotFoundError(f"缺少底库特征缓存: {cache_npy}")

    with roster_path.open("r", encoding="utf-8-sig", newline="") as f:
        roster_rows = list(csv.DictReader(f))

    roster_by_folder: dict[str, dict[str, str]] = {}
    all_roster_names: set[str] = set()
    for r in roster_rows:
        folder = p1_common.teacher_folder_name(r)
        roster_by_folder[folder] = r
        all_roster_names.add(r["name_jp"].strip())
        for tok in _split_aliases(r.get("aliases", "")):
            all_roster_names.add(tok)

    # 校验 25 位高危路人 + 10 位替补 100% 不在名单中
    overlaps = [n for n in (UNKNOWN_HARD_NAMES + UNKNOWN_HARD_BACKUP_NAMES) if n in all_roster_names]
    if overlaps:
        raise ValueError(f"unknown_hard 与 roster.csv 存在重叠: {overlaps}")

    teacher_dirs = [
        d for d in sorted(clean_root.iterdir(), key=lambda p: p.name)
        if d.is_dir() and not d.name.startswith("_")
    ]
    teachers: list[str] = []
    counts: list[int] = []
    owner_idx: list[int] = []
    for d in teacher_dirs:
        imgs = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if not imgs:
            continue
        ti = len(teachers)
        teachers.append(d.name)
        counts.append(len(imgs))
        owner_idx.extend([ti] * len(imgs))

    owner_arr = np.asarray(owner_idx, dtype=np.int32)
    g_ada = np.load(cache_npy)
    if g_ada.shape[0] != len(owner_arr):
        raise RuntimeError(f"特征缓存数量 ({g_ada.shape[0]}) 与底库净图数量 ({len(owner_arr)}) 不一致！")

    protos = np.zeros((len(teachers), g_ada.shape[1]), dtype=np.float32)
    intra_mean: dict[str, float] = {}
    count_map: dict[str, int] = {}
    for i, name in enumerate(teachers):
        feats = g_ada[owner_arr == i]
        mean_v = feats.mean(axis=0)
        mean_v /= max(float(np.linalg.norm(mean_v)), 1e-12)
        protos[i] = mean_v
        intra_mean[name] = float((feats @ mean_v).mean())
        count_map[name] = int(counts[i])

    sim_mat = protos @ protos.T
    selected_set: set[str] = set()
    targets: list[dict[str, Any]] = []

    def _add_known(folder: str, group: str, quota: int, extra: dict[str, Any] | None = None) -> None:
        r = roster_by_folder.get(folder, {})
        item: dict[str, Any] = {
            "target_id": folder,
            "is_unknown": False,
            "group": group,
            "quota": quota,
            "name_jp": r.get("name_jp", folder.split("_", 1)[-1]),
            "name_zh": r.get("name_zh", ""),
            "aliases": _split_aliases(r.get("aliases", "")),
            "studio_hint": r.get("studio_hint", ""),
            "clean_count": count_map.get(folder, 0),
            "intra_mean_sim": round(intra_mean.get(folder, 0.0), 4),
            "is_pilot": folder in PILOT_TARGET_IDS,
        }
        if extra:
            item.update(extra)
        targets.append(item)
        selected_set.add(folder)

    # 1. lookalike: Top-15 互不重叠的高相似撞脸对 (30 位 x 3 = 90 张)
    pair_candidates: list[tuple[float, str, str]] = []
    for i in range(len(teachers)):
        for j in range(i + 1, len(teachers)):
            pair_candidates.append((float(sim_mat[i, j]), teachers[i], teachers[j]))
    pair_candidates.sort(key=lambda x: -x[0])

    lookalike_pairs: list[list[Any]] = []
    for sim, t1, t2 in pair_candidates:
        if t1 in selected_set or t2 in selected_set:
            continue
        lookalike_pairs.append([t1, t2, round(sim, 4)])
        _add_known(t1, "lookalike", 3, {"pair_with": t2, "pair_sim": round(sim, 4)})
        _add_known(t2, "lookalike", 3, {"pair_with": t1, "pair_sim": round(sim, 4)})
        if len(lookalike_pairs) >= 15:
            break

    # 2. cross_era: 20 位 x 4 = 80 张（优先类内方差最大 + 有改名合并 aliases 记录者）
    cross_pool_alias = [
        t for t in teachers
        if t not in selected_set and count_map[t] >= 20 and roster_by_folder.get(t, {}).get("aliases", "").strip()
    ]
    cross_pool_alias.sort(key=lambda t: intra_mean[t])

    cross_pool_var = [
        t for t in teachers
        if t not in selected_set and count_map[t] >= 20
    ]
    cross_pool_var.sort(key=lambda t: intra_mean[t])

    cross_chosen: list[str] = []
    # 先确保包含方差 Top-15 中的未入选者，再补齐有 aliases 的改名合并老师，最终凑满 20 位
    for t in cross_pool_var:
        if len(cross_chosen) >= 15:
            break
        if t not in cross_chosen:
            cross_chosen.append(t)
    for t in cross_pool_alias:
        if len(cross_chosen) >= 20:
            break
        if t not in cross_chosen:
            cross_chosen.append(t)
    for t in cross_pool_var:
        if len(cross_chosen) >= 20:
            break
        if t not in cross_chosen:
            cross_chosen.append(t)

    for t in cross_chosen:
        _add_known(t, "cross_era", 4)

    # 3. low_shot: 15 位 x 2 = 30 张（4 <= count < 20，优先 8-19 张）
    low_pool_pref = [
        t for t in teachers if t not in selected_set and 8 <= count_map[t] < 20
    ]
    low_pool_pref.sort(key=lambda t: (count_map[t], t))
    low_pool_rest = [
        t for t in teachers if t not in selected_set and 4 <= count_map[t] < 8
    ]
    low_pool_rest.sort(key=lambda t: (-count_map[t], t))
    low_chosen = (low_pool_pref + low_pool_rest)[:15]
    for t in low_chosen:
        _add_known(t, "low_shot", 2)

    # 4. hard_video: 10 位 x 5 = 50 张（经典热门高频老师）
    hard_chosen: list[str] = []
    for t in HARD_VIDEO_PRIORITY:
        if len(hard_chosen) >= 10:
            break
        if t in count_map and t not in selected_set:
            hard_chosen.append(t)
    if len(hard_chosen) < 10:
        fallback = [t for t in teachers if t not in selected_set and count_map[t] >= 40]
        fallback.sort(key=lambda t: intra_mean[t])
        for t in fallback:
            if len(hard_chosen) >= 10:
                break
            hard_chosen.append(t)
    for t in hard_chosen:
        _add_known(t, "hard_video", 5)

    # 5. unknown_hard: 25 位 x 4 = 100 张
    for name in UNKNOWN_HARD_NAMES:
        tid = f"UNK_{name}"
        targets.append(
            {
                "target_id": tid,
                "is_unknown": True,
                "group": "unknown_hard",
                "quota": 4,
                "name_jp": name,
                "name_zh": "",
                "aliases": [],
                "studio_hint": "",
                "clean_count": 0,
                "intra_mean_sim": 0.0,
                "is_pilot": tid in PILOT_TARGET_IDS,
            }
        )

    # 6. 选项 A 自动替补池（low_shot_backup: 20-29 张未入选老师；unknown_hard_backup: 10 位名单外备选）
    low_backup_names = [
        t for t in teachers if t not in selected_set and 20 <= count_map[t] <= 29
    ]
    low_backup_names.sort(key=lambda t: (count_map[t], t))
    low_shot_backup: list[dict[str, Any]] = []
    for folder in low_backup_names:
        r = roster_by_folder.get(folder, {})
        low_shot_backup.append(
            {
                "target_id": folder,
                "is_unknown": False,
                "group": "low_shot",
                "quota": 2,
                "name_jp": r.get("name_jp", folder.split("_", 1)[-1]),
                "name_zh": r.get("name_zh", ""),
                "aliases": _split_aliases(r.get("aliases", "")),
                "studio_hint": r.get("studio_hint", ""),
                "clean_count": count_map.get(folder, 0),
                "intra_mean_sim": round(intra_mean.get(folder, 0.0), 4),
                "is_pilot": False,
                "is_backup": True,
            }
        )

    unknown_hard_backup: list[dict[str, Any]] = [
        {
            "target_id": f"UNK_{name}",
            "is_unknown": True,
            "group": "unknown_hard",
            "quota": 4,
            "name_jp": name,
            "name_zh": "",
            "aliases": [],
            "studio_hint": "",
            "clean_count": 0,
            "intra_mean_sim": 0.0,
            "is_pilot": False,
            "is_backup": True,
        }
        for name in UNKNOWN_HARD_BACKUP_NAMES
    ]

    # 汇总校验
    group_counts: dict[str, int] = {}
    group_quotas: dict[str, int] = {}
    for t in targets:
        g = t["group"]
        group_counts[g] = group_counts.get(g, 0) + 1
        group_quotas[g] = group_quotas.get(g, 0) + int(t["quota"])

    pilot_found = [t["target_id"] for t in targets if t["is_pilot"]]
    missing_pilots = [p for p in PILOT_TARGET_IDS if p not in pilot_found]
    if missing_pilots:
        raise RuntimeError(f"部分 pilot_targets 未进入目标池: {missing_pilots}")

    out_obj = {
        "version": 2,
        "total_targets": len(targets),
        "total_quota": sum(group_quotas.values()),
        "group_counts": group_counts,
        "group_quotas": group_quotas,
        "pilot_targets": PILOT_TARGET_IDS,
        "lookalike_pairs": lookalike_pairs,
        "targets": targets,
        "low_shot_backup": low_shot_backup,
        "unknown_hard_backup": unknown_hard_backup,
    }

    out_path = WORKSPACE / "configs" / "val_v2_targets.json"
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"已生成目标清单: {out_path}")
    print(f"总目标: {out_obj['total_targets']} 位 | 总配额: {out_obj['total_quota']} 张")
    print(f"分组人数: {group_counts}")
    print(f"分组配额: {group_quotas}")
    print(f"小样代表: {pilot_found}")
    print("\nTop-15 互不重叠撞脸对:")
    for t1, t2, s in lookalike_pairs:
        print(f"  sim={s:.4f} | {t1} <-> {t2}")
    print("\ncross_era (20):")
    print(" ", [t["target_id"] for t in targets if t["group"] == "cross_era"])
    print("\nlow_shot (15):")
    print(" ", [(t["target_id"], t["clean_count"]) for t in targets if t["group"] == "low_shot"])
    print("\nhard_video (10):")
    print(" ", [t["target_id"] for t in targets if t["group"] == "hard_video"])
    print(f"替补池: low_shot_backup={len(low_shot_backup)} 位 | unknown_hard_backup={len(unknown_hard_backup)} 位")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
