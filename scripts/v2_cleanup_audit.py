"""V2.1 一键清理脚本：清除 12 个历史旧目录 + R5_05a 终审检出的 31 对马甲/男优/重复项。

安全边界：
- 绝不修改 V1 资产（data/raw_faces_clean/、data/index/）；
- 同步清理 data/v2_main_clean、data/v2_additions_clean、data/raw_faces_distractors、
  对应候选缓存及 configs/v2_positive_additions.csv、configs/v2_distractors_roster.csv。
"""

from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import WORKSPACE, load_roster  # noqa: E402

# 1) 新增正类中确认的马甲或无头像男优 -> 彻底移出名单与目录
REMOVE_ADDITIONS = {
    "663_神坂ひなの",  # 200_神野ひな 马甲 (sim=0.9199)
    "668_ひがし",      # 男优/串脸 (sim=0.7750)
    "602_たむらあゆむ",  # 男优 (sim=0.7116)
    "692_つよぽん",    # 男优 (sim=0.6406)
}

# 2) 新增正类中因作品太少抓偏到共演女主的真实女优 -> 仅清空缓存，保留名单等待深度补采重抓
RESET_ADDITIONS = {
    "576_優梨まいな",
    "591_緒川はる",
    "565_みひな",
}

# 3) 负类护盾中确认的重名重复、男优露馅或高相似串脸 -> 彻底移出负类名单与目录
REMOVE_DISTRACTORS = {
    # 与新增正类同名同人（SWX 重复 person_id）
    "D319_篠田あゆみ",
    "D402_琥珀うた",
    "D398_佐倉ねね",
    "D376_百合川さら",
    "D144_折原ほのか",
    "D371_みづなれい",
    "D142_碧しの",
    "D166_鈴木さとみ",
    "D381_川越ゆい",
    "D352_木村つな",
    # 无头像男优靠女主脸露馅
    "D207_はるく",
    "D349_ふれんち",
    "D113_てくの",
    "D418_ふぁぶる",
    "D346_ぬらりひょん",
    "D272_あろは2世",
    "D387_ひむろっく",
    "D194_ねず男",
    "D146_ひぐらし",
    # 与主库/新增正类高相似碰撞或少图串人（负类宁缺毋滥）
    "D362_有賀ゆあ",
    "D174_吉川いと",
    "D226_一戸のぞみ",
    "D042_しおかわ雲丹",
}


def _rm_dir(path: Path) -> bool:
    if path.exists() and path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
        return True
    return False


def _filter_csv(csv_path: Path, remove_folders: set[str]) -> tuple[int, int]:
    if not csv_path.exists():
        return 0, 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    kept = [r for r in rows if r.get("folder") not in remove_folders]
    removed = len(rows) - len(kept)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(kept)
    return len(kept), removed


def main() -> int:
    roster_folders = {r["folder"] for r in load_roster()}

    # 1. 清理 data/v2_main_clean 中不在 data/roster.csv 的历史旧目录
    main_clean = WORKSPACE / "data" / "v2_main_clean"
    removed_main = []
    if main_clean.exists():
        for sub in sorted(main_clean.iterdir(), key=lambda p: p.name):
            if not sub.is_dir() or sub.name.startswith("_"):
                continue
            if sub.name not in roster_folders:
                _rm_dir(sub)
                _rm_dir(main_clean / "_heads" / sub.name)
                removed_main.append(sub.name)

    # 2. 清理新增正类中的马甲/男优 + 重置 3 个少图串脸缓存
    add_clean = WORKSPACE / "data" / "v2_additions_clean"
    add_cand = WORKSPACE / "data" / "v2_additions_candidates"
    removed_add_dirs = 0
    for folder in sorted(REMOVE_ADDITIONS):
        if _rm_dir(add_clean / folder):
            removed_add_dirs += 1
        _rm_dir(add_clean / "_heads" / folder)
        _rm_dir(add_cand / folder)

    reset_add_dirs = 0
    for folder in sorted(RESET_ADDITIONS):
        if _rm_dir(add_clean / folder):
            reset_add_dirs += 1
        _rm_dir(add_clean / "_heads" / folder)
        _rm_dir(add_cand / folder)

    add_kept, add_csv_rm = _filter_csv(WORKSPACE / "configs" / "v2_positive_additions.csv", REMOVE_ADDITIONS)

    # 3. 清理负类护盾中的重复/男优/碰撞项
    neg_clean = WORKSPACE / "data" / "raw_faces_distractors"
    neg_cand = WORKSPACE / "data" / "raw_faces_distractors_candidates"
    removed_neg_dirs = 0
    for folder in sorted(REMOVE_DISTRACTORS):
        if _rm_dir(neg_clean / folder):
            removed_neg_dirs += 1
        _rm_dir(neg_clean / "_heads" / folder)
        _rm_dir(neg_cand / folder)

    neg_kept, neg_csv_rm = _filter_csv(WORKSPACE / "configs" / "v2_distractors_roster.csv", REMOVE_DISTRACTORS)

    print("=" * 64)
    print(f"[主库旧目录清理] 移除 {len(removed_main)} 个历史旧目录: {removed_main}")
    print(f"[新增正类清理] 彻底移除 {removed_add_dirs} 目录 (名单删 {add_csv_rm} 条，剩 {add_kept} 位)；重置缓存 {reset_add_dirs} 位待重采")
    print(f"[负类护盾清理] 彻底移除 {removed_neg_dirs} 目录 (名单删 {neg_csv_rm} 条，剩 {neg_kept} 位)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
