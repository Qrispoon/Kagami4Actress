"""从 manko.fun (SWX) 全量发现 V2.1 热门高产正类候选、开集负类护盾候选与主库马甲排查。

核心三重防线：
1. 字符层：日文同形字（ト↔卜、ロ↔口、ニ↔二、カ↔力等）与新旧字体/繁简归一化去重；
2. 头像性别质检：InsightFace 自动识别头像性别，彻底剔除男优；
3. 主库向量撞脸抓马甲：将候选头像 512-d 特征与现有 541 位主库特征中心做全量余弦比对，
   命中 sim >= 0.58 自动拦截并记录至 configs/v2_alias_hits.csv，同时对新候选彼此去重（sim >= 0.65）。
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import WORKSPACE, load_face_app, load_roster  # noqa: E402
from sources.swx_catalog_source import (  # noqa: E402
    SWX_HEADERS,
    SwxClient,
    normalize_name_key,
)

MAJOR_STUDIOS = (
    "S1", "エスワン",
    "MOODYZ", "ムーディーズ",
    "IDEAPOCKET", "IDEA POCKET", "アイデアポケット",
    "KAWAII", "カワイイ",
    "MADONNA", "マドンナ",
    "PRESTIGE", "プレステージ",
    "FALENO", "ファレノ",
    "DAHLIA", "ダリア",
    "ATTACKERS", "アタッカーズ",
    "E-BODY", "イーボディ",
    "FITCH", "フィッチ",
    "OPPAI", "オッパイ",
    "HONNAKA", "本中",
    "PREMIUM", "プレミアム",
    "WANZ", "ワンズファクトリー",
    "SOD", "クリエイト",
    "DAS", "ダスッ",
    "MUKU", "無垢",
    "KIRAKIRA", "KIRA☆KIRA",
    "ROOKIE", "ルーキー",
    "KM PRODUCE", "ケイ・エム・プロデュース", "マックスエー",
)

KNOWN_MALE_ACTORS = {
    "しみけん", "清水健", "森林原人", "黒田悠斗", "沢井亮", "タツ", "貞松大輔", "鮫島",
    "吉村卓", "結城結弦", "小田切ジュン", "イセドン内村", "向理来", "藍井優太", "東惣介",
    "大島丈", "田淵正浩", "阿川陽志", "玉木玲", "トニー大木", "加藤鷹", "チョコボール向井",
    "花岡じった", "桜井ちんたろう", "南佳也", "平田つかさ", "羽田貴史", "沢木和也",
}

# 日文同形字（片假名↔汉字）与常见新旧/繁简异体字归一化表
HOMOGLYPH_TRANS = str.maketrans({
    "ト": "卜",
    "ロ": "口",
    "ニ": "二",
    "カ": "力",
    "エ": "工",
    "タ": "夕",
    "ハ": "八",
    "ー": "一",
    "澤": "沢",
    "櫻": "桜",
    "廣": "広",
    "邊": "辺",
    "邉": "辺",
    "齊": "斉",
    "斎": "斉",
    "齋": "斉",
    "眞": "真",
    "亞": "亜",
    "繪": "絵",
    "惠": "恵",
    "遙": "遥",
    "實": "実",
    "國": "国",
    "櫻": "桜",
    "嶋": "島",
    "濱": "浜",
    "髙": "高",
    "﨑": "崎",
})

ALL_KANA = list("あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわ")
_GPU_LOCK = threading.Lock()


def norm_key_strict(name: str) -> str:
    return normalize_name_key(name).translate(HOMOGLYPH_TRANS)


def _extract_jp_name(item: dict[str, Any]) -> tuple[str, list[str]]:
    aka = item.get("also_known_as")
    jp = ""
    aliases: list[str] = []
    if isinstance(aka, dict):
        jp = str(aka.get("jp") or "").strip()
        for k in ("tw", "cn", "en"):
            v = str(aka.get(k) or "").strip()
            if v and v != jp:
                aliases.append(v)
    elif isinstance(aka, list):
        for v in aka:
            if isinstance(v, str) and v.strip():
                aliases.append(v.strip())
    raw_name = str(item.get("name") or "").strip()
    if not jp:
        jp = raw_name
    elif raw_name and raw_name != jp and raw_name not in aliases:
        aliases.insert(0, raw_name)
    return jp, aliases


def _is_major_studio(maker: str) -> bool:
    up = (maker or "").upper()
    return any(s in up for s in MAJOR_STUDIOS)


def load_main_library_centers() -> tuple[list[str], np.ndarray]:
    """从现有主库候选嵌入快速计算 541 位主库老师的 L2 归一化特征中心。"""
    cand_root = WORKSPACE / "data" / "raw_faces_candidates"
    clean_root = WORKSPACE / "data" / "raw_faces_clean"
    names: list[str] = []
    centers: list[np.ndarray] = []
    for sub in sorted(clean_root.iterdir(), key=lambda p: p.name):
        if not sub.is_dir() or sub.name.startswith("_"):
            continue
        emb_p = cand_root / sub.name / "embeddings.npy"
        if not emb_p.exists():
            continue
        try:
            arr = np.load(emb_p)
            if arr.ndim != 2 or len(arr) == 0:
                continue
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.where(norms > 1e-12, norms, 1.0)
            c = arr.mean(axis=0).astype(np.float32)
            cn = float(np.linalg.norm(c))
            if cn > 1e-12:
                names.append(sub.name)
                centers.append(c / cn)
        except Exception:
            continue
    mat = np.stack(centers, axis=0) if centers else np.zeros((0, 512), dtype=np.float32)
    return names, mat


def fetch_avatar_face(
    url: str,
    face_app: Any,
    client: httpx.Client,
) -> tuple[int | None, np.ndarray | None]:
    """下载头像并返回 (gender: 0女/1男, 512-d normed embedding)。"""
    if not url or not url.startswith("http"):
        return None, None
    try:
        resp = client.get(url, headers=SWX_HEADERS, timeout=10.0)
        if resp.status_code != 200 or len(resp.content) < 1500:
            return None, None
        img = cv2.imdecode(np.frombuffer(resp.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None, None
        with _GPU_LOCK:
            faces = face_app.get(img)
        if not faces:
            return None, None
        # 选面积最大且置信度高的人脸
        face = max(faces, key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) * float(f.det_score))
        gender = int(getattr(face, "gender", -1)) if getattr(face, "gender", None) is not None else None
        emb = np.asarray(face.normed_embedding, dtype=np.float32)
        n = float(np.linalg.norm(emb))
        if n > 1e-12:
            emb = emb / n
        else:
            emb = None
        return gender, emb
    except Exception:
        return None, None


def main() -> int:
    parser = argparse.ArgumentParser(description="从 SWX 扫全发现热门正类、负类护盾并抓主库马甲")
    parser.add_argument("--pages-per-kana", type=int, default=3, help="每个假名抓取的演员目录页数")
    parser.add_argument("--kana-limit", type=int, default=45, help="扫描假名数量（45=全假名）")
    parser.add_argument("--max-inspect", type=int, default=2200, help="最多探查作品统计的候选人数")
    parser.add_argument("--workers", type=int, default=6, help="并发探查线程数")
    parser.add_argument("--min-pos-works", type=int, default=15, help="热门正类候选最少作品数")
    parser.add_argument("--min-neg-works", type=int, default=12, help="负类护盾候选最少作品数")
    parser.add_argument("--alias-sim-thresh", type=float, default=0.58, help="与主库撞脸/马甲余弦拦截阈值")
    parser.add_argument("--self-dup-thresh", type=float, default=0.65, help="新候选内部彼此马甲去重阈值")
    args = parser.parse_args()

    roster = load_roster()
    existing_keys: dict[str, str] = {}
    for row in roster:
        folder = row["folder"]
        for field in (row.get("name_jp", ""), row.get("aliases", "")):
            for part in re.split(r"[、,/（()）;；|\s]+", field or ""):
                nk = norm_key_strict(part)
                if len(nk) >= 2:
                    existing_keys[nk] = folder
    print(f"已加载主库归一化排除键: {len(existing_keys)} 条（覆盖 {len(roster)} 位老师）")

    main_names, main_centers = load_main_library_centers()
    print(f"已加载主库特征中心矩阵: {len(main_names)} 位老师 ({main_centers.shape})")

    swx = SwxClient(min_delay=0.03, max_delay=0.08)
    host = swx.connect()
    print(f"SWX 连接成功: {host}")

    raw_actors: dict[str, dict[str, Any]] = {}
    homoglyph_skipped: list[dict[str, Any]] = []
    kana_list = ALL_KANA[: args.kana_limit]

    with httpx.Client(timeout=15.0, follow_redirects=True, headers=SWX_HEADERS) as cli:
        for idx_k, ch in enumerate(kana_list, 1):
            for page in range(1, args.pages_per_kana + 1):
                _, items = swx.search_actresses_page(keyword=ch, page=page, client=cli)
                if not items:
                    break
                for it in items:
                    pid = str(it.get("person_id") or "").strip()
                    if not pid or pid in raw_actors:
                        continue
                    jp_name, aliases = _extract_jp_name(it)
                    if not jp_name or len(jp_name) < 2 or jp_name in KNOWN_MALE_ACTORS:
                        continue
                    keys = [norm_key_strict(jp_name)] + [norm_key_strict(a) for a in aliases]
                    hit_main = next((existing_keys[k] for k in keys if k in existing_keys), None)
                    if hit_main:
                        if normalize_name_key(jp_name) != normalize_name_key(hit_main.split("_", 1)[-1]):
                            homoglyph_skipped.append(
                                {
                                    "person_id": pid,
                                    "name_jp": jp_name,
                                    "matched_main": hit_main,
                                    "match_type": "homoglyph_or_alias",
                                    "sim": 1.0,
                                    "total_works": "",
                                }
                            )
                        continue
                    raw_actors[pid] = {
                        "person_id": pid,
                        "name_jp": jp_name,
                        "aliases": "|".join(aliases[:3]),
                        "profile_path": str(it.get("profile_path") or ""),
                    }
            if idx_k % 10 == 0 or idx_k == len(kana_list):
                print(f"  假名目录扫描: {idx_k}/{len(kana_list)}，已收集非主库候选 {len(raw_actors)} 位")
            if len(raw_actors) >= args.max_inspect:
                break

    candidates = list(raw_actors.values())[: args.max_inspect]
    print(f"开始并发统计 {len(candidates)} 位候选的作品数、厂牌与活跃年份...")

    def _inspect_works(actor: dict[str, Any]) -> dict[str, Any] | None:
        with httpx.Client(timeout=15.0, follow_redirects=True, headers=SWX_HEADERS) as cli:
            res = swx._get_json(
                "/swx/movie/search",
                {"person_id": actor["person_id"], "page": 1, "size": 30},
                client=cli,
            )
            if not res:
                return None
            outer, items = res
            total = int(outer.get("total") or 0)
            if not isinstance(items, list) or total < min(args.min_pos_works, args.min_neg_works):
                return None
            years: list[int] = []
            makers = Counter()
            major_hits = 0
            for m in items:
                if not isinstance(m, dict):
                    continue
                ds = str(m.get("share_date") or m.get("startyear") or "")
                ym = re.match(r"^(19|20)\d{2}", ds)
                if ym:
                    years.append(int(ym.group(0)))
                mk = str(m.get("maker") or "").strip()
                if mk:
                    makers[mk] += 1
                    if _is_major_studio(mk):
                        major_hits += 1
            latest_year = max(years) if years else 0
            earliest_year = min(years) if years else 0
            top_makers = " / ".join(k for k, _ in makers.most_common(3))
            return {
                **actor,
                "total_works": total,
                "latest_year": latest_year,
                "earliest_year": earliest_year,
                "major_ratio": round(major_hits / max(1, len(items)), 2),
                "top_makers": top_makers,
            }

    enriched: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_inspect_works, a) for a in candidates]
        for idx, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            if r:
                enriched.append(r)
            if idx % 200 == 0 or idx == len(candidates):
                print(f"  作品统计进度: {idx}/{len(candidates)}，达标高产候选 {len(enriched)} 位")

    # 按作品数降序，后续头像向量自去重时优先保留作品更多的条目
    enriched.sort(key=lambda x: (-x["total_works"], -x["latest_year"]))

    print(f"初始化 InsightFace (CUDA)，开始对 {len(enriched)} 位高产候选执行【性别剔男优 + 主库撞脸抓马甲】...")
    face_app = load_face_app(det_size=(640, 640))

    alias_hits: list[dict[str, Any]] = list(homoglyph_skipped)
    male_dropped = 0
    self_dup_dropped = 0
    verified: list[dict[str, Any]] = []
    verified_embs: list[np.ndarray] = []

    def _avatar_job(row: dict[str, Any]) -> tuple[dict[str, Any], int | None, np.ndarray | None]:
        with httpx.Client(timeout=12.0, follow_redirects=True, headers=SWX_HEADERS) as cli:
            g, emb = fetch_avatar_face(row.get("profile_path", ""), face_app, cli)
            return row, g, emb

    avatar_results: list[tuple[dict[str, Any], int | None, np.ndarray | None]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_avatar_job, r) for r in enriched]
        for idx, fut in enumerate(as_completed(futs), 1):
            avatar_results.append(fut.result())
            if idx % 150 == 0 or idx == len(enriched):
                print(f"  头像质检与马甲比对进度: {idx}/{len(enriched)}")

    # 按作品数降序稳定处理自去重
    avatar_results.sort(key=lambda x: (-x[0]["total_works"], -x[0]["latest_year"]))

    for row, gender, emb in avatar_results:
        if gender == 1:
            male_dropped += 1
            continue
        avatar_status = "no_face"
        max_main_sim = 0.0
        matched_main = ""
        if emb is not None:
            avatar_status = "ok"
            if len(main_centers) > 0:
                sims = main_centers @ emb
                best_i = int(np.argmax(sims))
                max_main_sim = float(sims[best_i])
                matched_main = main_names[best_i]
                if max_main_sim >= args.alias_sim_thresh:
                    alias_hits.append(
                        {
                            "person_id": row["person_id"],
                            "name_jp": row["name_jp"],
                            "matched_main": matched_main,
                            "match_type": "face_vector_hit",
                            "sim": round(max_main_sim, 4),
                            "total_works": row["total_works"],
                        }
                    )
                    continue
            if verified_embs:
                v_mat = np.stack(verified_embs, axis=0)
                if float(np.max(v_mat @ emb)) >= args.self_dup_thresh:
                    self_dup_dropped += 1
                    continue
            verified_embs.append(emb)

        row["avatar_status"] = avatar_status
        row["max_main_sim"] = round(max_main_sim, 4)
        row["nearest_main"] = matched_main
        verified.append(row)

    positives: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    for r in verified:
        is_modern_major = (
            r["latest_year"] >= 2018
            and r["major_ratio"] >= 0.25
            and r["total_works"] >= args.min_pos_works
        )
        if is_modern_major:
            positives.append(r)
        elif r["total_works"] >= args.min_neg_works:
            negatives.append(r)

    positives.sort(key=lambda x: (-x["latest_year"], -x["total_works"]))
    negatives.sort(key=lambda x: (-x["total_works"], x["latest_year"]))

    fields = [
        "person_id", "name_jp", "aliases", "total_works", "earliest_year", "latest_year",
        "major_ratio", "top_makers", "avatar_status", "max_main_sim", "nearest_main",
    ]
    pos_path = WORKSPACE / "configs" / "v2_positive_candidates.csv"
    neg_path = WORKSPACE / "configs" / "v2_distractors_candidates.csv"
    alias_path = WORKSPACE / "configs" / "v2_alias_hits.csv"

    for path, rows in ((pos_path, positives), (neg_path, negatives)):
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    with alias_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["person_id", "name_jp", "matched_main", "match_type", "sim", "total_works"],
        )
        w.writeheader()
        w.writerows(alias_hits)

    print("=" * 64)
    print(f"剔除男优: {male_dropped} 位 | 拦截主库同形字/马甲: {len(alias_hits)} 位 | 候选内部去重: {self_dup_dropped} 位")
    print(f"纯净热门主流高产正类候选: {len(positives)} 位 -> {pos_path}")
    print(f"纯净同域非主库负类护盾候选: {len(negatives)} 位 -> {neg_path}")
    print(f"抓到的主库马甲清单: {len(alias_hits)} 条 -> {alias_path}")
    if alias_hits:
        print("抓包主库马甲示例 (前 15 条):")
        for h in alias_hits[:15]:
            print(f"  {h['name_jp']} -> {h['matched_main']} ({h['match_type']}, sim={h['sim']}, works={h['total_works']})")
    if positives:
        print("纯净热门正类 Top 20 预览:")
        for p in positives[:20]:
            print(
                f"  {p['name_jp']} | 作品={p['total_works']} | 年份={p['earliest_year']}~{p['latest_year']} "
                f"| 厂牌={p['top_makers']} | avatar={p['avatar_status']} | sim={p['max_main_sim']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
