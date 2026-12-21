"""《地狱考卷 v2 · 精简完全体》Track A 定向挖矿、AI 反向筛难与远控纯人头对照拼图脚本。

严守项目红线：
1. 100% 番号隔离：严格排除 raw_faces_clean 与 raw_faces_candidates 中已出现的番号；
2. 优先从动态预览视频抽帧（阅后即焚删除临时 MP4），仅不足时补官方剧照；
3. 全程仅落盘 112x112 对齐纯人脸与 256x256 纯人头预览，绝不保存或展示整帧；
4. 使用 AdaFace + glintr100 反向筛难：踢掉共演杂脸、降权送分大头照、锁定高危难负样本；
5. 使用 Pillow + 中日文系统字体生成远控反重力可直接高清查看的左右对照编号拼图。
"""

from __future__ import annotations

import argparse
import html as html_lib
import importlib.util
import json
import os
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from insightface.utils.face_align import norm_crop
from PIL import Image, ImageDraw, ImageFont
from sklearn.cluster import DBSCAN

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import p1_common  # noqa: E402

# 关键避坑：必须在 import onnxruntime / insightface 前注册 CUDA DLL 并提前 import torch
p1_common.setup_cuda_dll_dirs()
import torch  # noqa: E402
import onnxruntime as ort  # noqa: E402

ort.set_default_logger_severity(3)

import adaface_backbone  # noqa: E402

WORKSPACE = p1_common.WORKSPACE

GROUP_LABELS_ZH = {
    "lookalike": "撞脸修罗",
    "cross_era": "跨年代妆",
    "low_shot": "长尾少图",
    "hard_video": "高难视频",
    "unknown_hard": "高危路人",
}
GROUP_COLORS = {
    "lookalike": (255, 110, 160),
    "cross_era": (110, 190, 255),
    "low_shot": (255, 195, 75),
    "hard_video": (180, 130, 255),
    "unknown_hard": (95, 225, 165),
}
TAG_SHORT_ZH = {
    "sharp": "清",
    "blur_mid": "中糊",
    "blur_hard": "重糊",
    "side_face": "侧",
    "tilt_pitch": "俯仰",
    "small_face": "小脸",
    "low_det": "低置",
}


def load_fetch_module():
    mod_path = SCRIPT_DIR / "01_fetch_and_crop.py"
    spec = importlib.util.spec_from_file_location("fetch_and_crop_mod", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def code_key(code: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (code or "").upper())


def canonical_code(code: str) -> str:
    """将番号统一归一化为去厂商前缀、去前导零的形式，例如 H_237NACT00239 / MIDV-00604 -> NACT239 / MIDV604。"""
    s = re.sub(r"[^A-Z0-9]", "", (code or "").upper())
    if not s:
        return ""
    m = re.search(r"([A-Z]{2,8})0*(\d{1,6})$", s)
    if m:
        return f"{m.group(1)}{m.group(2)}"
    m2 = re.search(r"([A-Z]{2,8})0*(\d{2,6})", s)
    if m2:
        return f"{m2.group(1)}{m2.group(2)}"
    return s


def hamming_dist_hex(hex_a: str, hex_b: str) -> int:
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norms, eps)


def imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码图像: {path}")
    return img


def imwrite_unicode(path: Path, img_bgr: np.ndarray, params: list[int] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".png"
    ok, buf = cv2.imencode(ext, img_bgr, params or [])
    if not ok:
        raise RuntimeError(f"无法编码图像: {path}")
    buf.tofile(str(path))


def collect_exclusions(
    target_id: str,
    clean_root: Path,
    cand_root: Path,
    is_unknown: bool,
) -> tuple[set[str], set[str], list[str]]:
    """收集该老师在 raw_faces_clean / raw_faces_candidates 中全部已用番号、SHA-256 与 dHash。"""
    exclude_codes: set[str] = set()
    exclude_shas: set[str] = set()
    exclude_dhashes: list[str] = []
    if is_unknown:
        return exclude_codes, exclude_shas, exclude_dhashes

    clean_dir = clean_root / target_id
    if clean_dir.exists():
        for p in clean_dir.glob("*.png"):
            exclude_shas.add(p1_common.sha256_file(p))
            try:
                exclude_dhashes.append(p1_common.dhash_112(imread_unicode(p)))
            except Exception:
                pass
            # 兼容 001_MIDV605_gallery_0001.png 与 m525_001_MIDV605_gallery_0001.png
            parts = p.stem.split("_")
            for tok in parts:
                if re.search(r"[A-Za-z]{2,}", tok) and re.search(r"\d{2,}", tok):
                    ck = code_key(tok)
                    cc = canonical_code(tok)
                    if ck:
                        exclude_codes.add(ck)
                    if cc:
                        exclude_codes.add(cc)

    meta_path = cand_root / target_id / "metadata.jsonl"
    if meta_path.exists():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                raw_c = obj.get("code", "")
                ck = code_key(raw_c)
                cc = canonical_code(raw_c)
                if ck:
                    exclude_codes.add(ck)
                if cc:
                    exclude_codes.add(cc)
            except Exception:
                continue

    return exclude_codes, exclude_shas, exclude_dhashes


def load_gallery_index(clean_root: Path) -> dict[str, Any]:
    """加载 540 位老师的 AdaFace 与 glintr100 特征与原型索引。"""
    teacher_dirs = [
        d for d in sorted(clean_root.iterdir(), key=lambda p: p.name)
        if d.is_dir() and not d.name.startswith("_")
    ]
    teachers: list[str] = []
    gallery_paths: list[Path] = []
    owner_idx: list[int] = []
    for d in teacher_dirs:
        imgs = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if not imgs:
            continue
        ti = len(teachers)
        teachers.append(d.name)
        for p in imgs:
            gallery_paths.append(p)
            owner_idx.append(ti)

    owner_arr = np.asarray(owner_idx, dtype=np.int32)
    g_ada = np.load(WORKSPACE / "experiments" / "cache" / "gallery_adaface_ir101_model_tta0.npy")
    g_glt = np.load(WORKSPACE / "experiments" / "cache" / "gallery_glintr100_glintr100_tta0.npy")
    if g_ada.shape[0] != len(owner_arr) or g_glt.shape[0] != len(owner_arr):
        raise RuntimeError("底库特征缓存与 data/raw_faces_clean/ 图像数量不一致，请先重跑 03_eval_and_report.py")

    p_ada = np.zeros((len(teachers), g_ada.shape[1]), dtype=np.float32)
    p_glt = np.zeros((len(teachers), g_glt.shape[1]), dtype=np.float32)
    cols_by_t: dict[int, np.ndarray] = {}
    default_ref_head: dict[int, str] = {}
    for i in range(len(teachers)):
        cols = np.where(owner_arr == i)[0]
        cols_by_t[i] = cols
        p_ada[i] = l2_normalize(g_ada[cols].mean(axis=0, keepdims=True), axis=1)[0]
        p_glt[i] = l2_normalize(g_glt[cols].mean(axis=0, keepdims=True), axis=1)[0]
        # 启动时一次性预计算每位老师最清晰正脸标准参考头
        sims_to_proto = g_ada[cols] @ p_ada[i]
        top_local = np.argsort(-sims_to_proto)[: min(5, len(cols))]
        best_p = gallery_paths[int(cols[int(top_local[0])])]
        best_lap = -1.0
        for loc_i in top_local:
            cand_p = gallery_paths[int(cols[int(loc_i)])]
            try:
                im = imread_unicode(cand_p)
                gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                lv = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                if lv > best_lap:
                    best_lap = lv
                    best_p = cand_p
            except Exception:
                continue
        rel_h = clean_root / "_heads" / best_p.parent.name / f"{best_p.stem}.jpg"
        default_ref_head[i] = str(rel_h if rel_h.exists() else best_p)

    return {
        "teachers": teachers,
        "t2i": {name: i for i, name in enumerate(teachers)},
        "gallery_paths": gallery_paths,
        "owner_arr": owner_arr,
        "cols_by_t": cols_by_t,
        "default_ref_head": default_ref_head,
        "g_ada": g_ada,
        "g_glt": g_glt,
        "p_ada": p_ada,
        "p_glt": p_glt,
    }


def extract_dual_embeddings(
    ada_model: torch.nn.Module,
    glint_model: Any,
    device: torch.device,
    imgs_bgr: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    if not imgs_bgr:
        return np.zeros((0, 512), dtype=np.float32), np.zeros((0, 512), dtype=np.float32)

    ada_chunks: list[np.ndarray] = []
    glt_chunks: list[np.ndarray] = []
    bs = 64
    for start in range(0, len(imgs_bgr), bs):
        sub = imgs_bgr[start : start + bs]
        rgb = np.stack(
            [(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - 0.5) / 0.5 for im in sub],
            axis=0,
        )
        t = torch.from_numpy(np.ascontiguousarray(np.transpose(rgb, (0, 3, 1, 2)))).to(device)
        with torch.no_grad():
            f_ada = ada_model(t).detach().cpu().numpy().astype(np.float32)
        ada_chunks.append(l2_normalize(f_ada, axis=1))

        f_glt = np.asarray(glint_model.get_feat(sub), dtype=np.float32)
        glt_chunks.append(l2_normalize(f_glt, axis=1))

    return np.vstack(ada_chunks), np.vstack(glt_chunks)


def fetch_fresh_works(
    fetch_mod: Any,
    client: httpx.Client,
    target: dict[str, Any],
    exclude_codes: set[str],
    max_works: int = 8,
) -> list[dict[str, Any]]:
    """按编号隔离原则抓取全新未入库作品，优先 JavTrailers，不足时补充厂牌官网/MGS/AV-Wiki。"""
    name_variants: list[str] = [target["name_jp"]]
    for a in target.get("aliases", []):
        if a and a not in name_variants:
            name_variants.append(a)

    seen_keys = set(exclude_codes)
    # 同步补齐常见 DMM 补零形式，让 fetch_javtrailers_works 内部也直接跳过旧番号节省请求
    for ex in list(exclude_codes):
        m_ex = re.match(r"^([A-Z]{2,8})(\d{1,5})$", ex)
        if m_ex:
            pref, num_s = m_ex.group(1), int(m_ex.group(2))
            for width in (3, 4, 5):
                seen_keys.add(f"{pref}{num_s:0{width}d}")
    fresh_works: list[dict[str, Any]] = []

    def _add_works(items: list[dict[str, Any]]) -> None:
        for w in items:
            raw_c = w.get("code", "")
            ck = code_key(raw_c)
            cc = canonical_code(raw_c)
            if not ck or ck in seen_keys or (cc and cc in seen_keys):
                continue
            seen_keys.add(ck)
            if cc:
                seen_keys.add(cc)
            fresh_works.append(w)

    # 1. 主路由：JavTrailers（直接给 DMM CDN mp4_urls 与 image_urls）
    try:
        jt_works = fetch_mod.fetch_javtrailers_works(client, name_variants, max_works=max_works, exclude_codes=seen_keys)
        _add_works(jt_works)
    except Exception as exc:
        print(f"    [JT警告] {target['target_id']}: {exc}")

    # 2. 若新作品不足 4 部，优先补 Japanese Wikipedia FANZA（跨年代经典作品极全！）
    if len(fresh_works) < 4:
        try:
            jw_works = fetch_mod.fetch_jawiki_fanza_works(client, name_variants, max_works=max_works, exclude_codes=seen_keys)
            _add_works(jw_works)
        except Exception as exc:
            print(f"    [JAWiki警告] {target['target_id']}: {exc}")

    # 3. 仍不足则补 AV-Wiki FANZA / MGS / 厂牌官网
    if len(fresh_works) < 4:
        try:
            avw_works = fetch_mod.fetch_avwiki_fanza_works(client, name_variants, max_works=max_works, exclude_codes=seen_keys)
            _add_works(avw_works)
        except Exception as exc:
            print(f"    [AVWiki警告] {target['target_id']}: {exc}")

    if len(fresh_works) < 4:
        try:
            mgs_works = fetch_mod.fetch_mgs_works(client, name_variants, max_works=max_works)
            _add_works(mgs_works)
        except Exception as exc:
            print(f"    [MGS警告] {target['target_id']}: {exc}")

    if len(fresh_works) < 3:
        for site_name in fetch_mod.build_route_plan(target.get("studio_hint", ""))[:2]:
            base_url = fetch_mod.CA_WILL_SITES.get(site_name)
            if not base_url:
                continue
            try:
                cw_works = fetch_mod.fetch_cawill_works(client, site_name, base_url, name_variants, max_works=max_works)
                _add_works(cw_works)
            except Exception:
                continue
            if len(fresh_works) >= 4:
                break

    # 优先排布带 mp4_urls 的作品，贴近动态截图真实难帧
    fresh_works.sort(key=lambda w: (0 if w.get("mp4_urls") else 1, -len(w.get("image_urls") or w.get("gallery_urls") or [])))
    return fresh_works[:max_works]


def _decode_safe_intro_frames(video_path: Path, num_frames: int = 16) -> list[np.ndarray]:
    """仅抽取预览视频 6%-42% 的日常/剧情区间，避开片头'作品紹介'字幕与后半段大尺度特写。"""
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            return frames
        start_f = max(0, int(total * 0.06))
        end_f = max(start_f + 1, int(total * 0.42))
        idxs = np.linspace(start_f, end_f, num=min(num_frames, max(1, end_f - start_f)), dtype=int)
        seen: set[int] = set()
        for fi in idxs:
            f_idx = int(fi)
            if f_idx in seen:
                continue
            seen.add(f_idx)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                frames.append(frame)
    finally:
        cap.release()
    return frames


def _has_close_neighbor_face(idx: int, faces: list[Any]) -> bool:
    """若当前脸与帧内另一张脸框过于贴近或重叠，判定为接吻/贴脸特写并跳过。"""
    b1 = [float(v) for v in faces[idx].bbox[:4]]
    cx1, cy1 = (b1[0] + b1[2]) * 0.5, (b1[1] + b1[3]) * 0.5
    w1, h1 = max(1.0, b1[2] - b1[0]), max(1.0, b1[3] - b1[1])
    for j, other in enumerate(faces):
        if j == idx:
            continue
        b2 = [float(v) for v in other.bbox[:4]]
        cx2, cy2 = (b2[0] + b2[2]) * 0.5, (b2[1] + b2[3]) * 0.5
        w2 = max(1.0, b2[2] - b2[0])
        ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = w1 * h1 + max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1])) - inter
        if union > 0 and (inter / union) > 0.02:
            return True
        dist = float(np.hypot(cx1 - cx2, cy1 - cy2))
        if dist < 1.15 * max(w1, w2):
            return True
    return False


def collect_raw_faces_from_works(
    fetch_mod: Any,
    client: httpx.Client,
    face_app: Any,
    gpu_lock: threading.Lock,
    works: list[dict[str, Any]],
    target_quota: int,
    frames_per_video: int = 16,
    still_limit: int = 6,
) -> list[dict[str, Any]]:
    """优先从 preview_mp4 前段 6%-42% 阅后即焚抽帧，不足时再补官方剧照前 6 张。"""
    raw_faces: list[dict[str, Any]] = []
    min_raw_goal = max(16, target_quota * 5)
    codes_with_faces: set[str] = set()

    def _scan_frame(frame_bgr: np.ndarray, code: str, site: str, source_type: str, cast_count: int) -> int:
        try:
            with gpu_lock:
                faces = face_app.get(frame_bgr)
        except Exception:
            return 0
        added = 0
        for fi, face in enumerate(faces):
            gender = getattr(face, "gender", None)
            if gender is not None and int(gender) == 0:
                continue
            x1, y1, x2, y2 = [float(v) for v in face.bbox[:4]]
            if min(x2 - x1, y2 - y1) < 40.0 or float(face.det_score) < 0.62:
                continue
            if _has_close_neighbor_face(fi, faces):
                continue
            try:
                aligned = norm_crop(frame_bgr, landmark=face.kps, image_size=112)
            except Exception:
                continue
            head = p1_common.crop_head_safe(frame_bgr, face.bbox, out_size=256)
            metrics = p1_common.compute_face_metrics(frame_bgr, face)
            dh = p1_common.dhash_112(aligned)
            raw_faces.append(
                {
                    "code": code,
                    "site": site,
                    "source_type": source_type,
                    "cast_count": cast_count,
                    "aligned": aligned,
                    "head": head,
                    "dhash": dh,
                    "metrics": metrics,
                }
            )
            codes_with_faces.add(code)
            added += 1
        return added

    # Phase A: 优先动态预览 MP4 前段 6%-42%（阅后即焚）
    for work in works:
        if len(raw_faces) >= min_raw_goal and len(codes_with_faces) >= 2:
            break
        mp4_urls = work.get("mp4_urls", [])
        if not mp4_urls:
            continue
        w_cast = int(work.get("cast_count") or 1)
        for mp4_url in mp4_urls:
            tmp_path: Path | None = None
            try:
                with client.stream("GET", mp4_url, timeout=22.0) as resp:
                    if resp.status_code != 200:
                        continue
                    ctype = resp.headers.get("content-type", "").lower()
                    if "text/html" in ctype:
                        continue
                    clen = int(resp.headers.get("content-length") or 0)
                    if clen > 80 * 1024 * 1024:
                        continue
                    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
                        tmp_path = Path(tf.name)
                        dl = 0
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            dl += len(chunk)
                            if dl > 80 * 1024 * 1024:
                                raise RuntimeError("mp4 too large")
                            tf.write(chunk)
                if dl < 80_000:
                    continue
                frames = _decode_safe_intro_frames(tmp_path, frames_per_video)
                for fr in frames:
                    _scan_frame(fr, work["code"], work["site"], "preview_mp4", w_cast)
                break
            except Exception:
                continue
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)

    # Phase B: 若动态帧候选还不够多，补扫官方剧照前 6 张日常/封面图
    if len(raw_faces) < max(target_quota * 4, 14) or len(codes_with_faces) < 2:
        for work in works:
            if len(raw_faces) >= min_raw_goal and len(codes_with_faces) >= 2:
                break
            w_cast = int(work.get("cast_count") or 1)
            urls = (work.get("image_urls") or work.get("gallery_urls") or [])[:still_limit]
            for url in urls:
                try:
                    _, raw_bytes = fetch_mod._download_image_bytes(url)
                    if not raw_bytes:
                        continue
                    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is None:
                        continue
                    _scan_frame(frame, work["code"], work["site"], "gallery", w_cast)
                except Exception:
                    continue

    return raw_faces


def _greedy_select(
    items: list[dict[str, Any]],
    embs_ada: np.ndarray,
    limit: int,
    max_per_code: int = 2,
    cos_thresh: float = 0.88,
    dh_thresh: int = 6,
) -> list[int]:
    order = sorted(range(len(items)), key=lambda i: -items[i]["hard_score"])
    selected: list[int] = []
    code_cnt: dict[str, int] = {}

    for pass_idx, (mc, ct, dt) in enumerate([(max_per_code, cos_thresh, dh_thresh), (max_per_code + 1, 0.94, 4)]):
        for i in order:
            if len(selected) >= limit:
                break
            if i in selected:
                continue
            c = items[i]["code"]
            if code_cnt.get(c, 0) >= mc:
                continue
            dup = False
            for j in selected:
                if float(embs_ada[i] @ embs_ada[j]) >= ct or hamming_dist_hex(items[i]["dhash"], items[j]["dhash"]) <= dt:
                    dup = True
                    break
            if dup:
                continue
            selected.append(i)
            code_cnt[c] = code_cnt.get(c, 0) + 1
        if len(selected) >= limit:
            break
    return selected


def mine_single_target(
    target: dict[str, Any],
    fetch_mod: Any,
    client: httpx.Client,
    face_app: Any,
    ada_model: torch.nn.Module,
    glint_model: Any,
    device: torch.device,
    gpu_lock: threading.Lock,
    g_index: dict[str, Any],
    clean_root: Path,
    cand_root: Path,
    out_root: Path,
    resume: bool,
) -> dict[str, Any]:
    tid = target["target_id"]
    is_unk = bool(target["is_unknown"])
    quota = int(target["quota"])
    keep_limit = quota + 2  # 多留 2 张余地供主人筛选

    meta_out = out_root / "meta" / f"{tid}.json"
    if resume and meta_out.exists():
        try:
            old = json.loads(meta_out.read_text(encoding="utf-8"))
            print(f"[跳过已处理] {tid}: {old.get('num_candidates', 0)} 张 ({old.get('status')})")
            return old
        except Exception:
            pass

    max_works = 5 if quota <= 3 else 7
    exclude_codes, exclude_shas, exclude_dhashes = collect_exclusions(tid, clean_root, cand_root, is_unk)
    works = fetch_fresh_works(fetch_mod, client, target, exclude_codes, max_works=max_works)
    print(f"  [{tid}] ({target['group']}) 排除旧番号 {len(exclude_codes)} 个 -> 找到新作品 {len(works)} 部: {[w['code'] for w in works[:5]]}")

    if not works:
        res = {"target_id": tid, "group": target["group"], "is_unknown": is_unk, "quota": quota, "num_candidates": 0, "status": "no_fresh_works", "items": []}
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        meta_out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return res

    still_limit = 8 if is_unk else 6
    raw_faces = collect_raw_faces_from_works(
        fetch_mod, client, face_app, gpu_lock, works,
        target_quota=quota, frames_per_video=16, still_limit=still_limit,
    )
    print(f"  [{tid}] 新作品共切出候选脸 {len(raw_faces)} 张")
    if not raw_faces:
        res = {"target_id": tid, "group": target["group"], "is_unknown": is_unk, "quota": quota, "num_candidates": 0, "status": "no_faces", "items": []}
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        meta_out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return res

    aligned_imgs = [rf["aligned"] for rf in raw_faces]
    with gpu_lock:
        embs_ada, embs_glt = extract_dual_embeddings(ada_model, glint_model, device, aligned_imgs)

    teachers: list[str] = g_index["teachers"]
    t2i: dict[str, int] = g_index["t2i"]
    p_ada: np.ndarray = g_index["p_ada"]
    p_glt: np.ndarray = g_index["p_glt"]
    g_ada: np.ndarray = g_index["g_ada"]
    cols_by_t: dict[int, np.ndarray] = g_index["cols_by_t"]
    default_ref_head: dict[int, str] = g_index["default_ref_head"]

    def _ref_head_for_teacher(t_idx: int, q_emb: np.ndarray) -> str:
        return default_ref_head[t_idx]

    sim_ada_all = embs_ada @ p_ada.T
    sim_glt_all = embs_glt @ p_glt.T

    filtered: list[dict[str, Any]] = []
    filtered_embs: list[np.ndarray] = []
    safety_aborted = False
    cluster_max_sim = 0.0

    if not is_unk:
        gt_idx = t2i[tid]
        gt_cols = cols_by_t[gt_idx]
        gt_max_sims = (embs_ada @ g_ada[gt_cols].T).max(axis=1)

        for i, rf in enumerate(raw_faces):
            # 像素/感知哈希防泄露检查
            if any(hamming_dist_hex(rf["dhash"], dh) <= 6 for dh in exclude_dhashes):
                continue

            sim_ada_gt = float(sim_ada_all[i, gt_idx])
            max_ada_gt = float(gt_max_sims[i])
            sim_glt_gt = float(sim_glt_all[i, gt_idx])

            # 防共演过滤（单人基础下限 + 多人作品明显更像其他库内老师则直接踢除）
            if sim_ada_gt < 0.28 or max_ada_gt < 0.34:
                continue

            ord_a = np.argsort(-sim_ada_all[i])
            top1_a = int(ord_a[0])
            top2_a = int(ord_a[1])
            margin_a = float(sim_ada_all[i, top1_a] - sim_ada_all[i, top2_a])
            if int(rf.get("cast_count", 1)) > 1 and top1_a != gt_idx and (float(sim_ada_all[i, top1_a]) - sim_ada_gt) >= 0.15:
                continue
            top1_g = int(np.argmax(sim_glt_all[i]))

            tags = rf["metrics"].get("tags", [])
            hs = 0.0
            if rf["source_type"] == "preview_mp4":
                hs += 2.0
            if "blur_hard" in tags:
                hs += 1.8
            elif "blur_mid" in tags:
                hs += 1.0
            if "side_face" in tags:
                hs += 1.3
            if "tilt_pitch" in tags:
                hs += 0.9
            if "small_face" in tags:
                hs += 1.5

            if 0.30 <= sim_ada_gt <= 0.60:
                hs += 2.2
            elif 0.60 < sim_ada_gt <= 0.68:
                hs += 1.0
            elif sim_ada_gt > 0.75 and "sharp" in tags and "side_face" not in tags:
                hs -= 2.5

            if top1_a != gt_idx or top1_g != gt_idx:
                hs += 2.0
            if margin_a < 0.18:
                hs += 1.2

            filtered.append(
                {
                    **rf,
                    "ada_sim": round(sim_ada_gt, 4),
                    "glt_sim": round(sim_glt_gt, 4),
                    "top1_ada": teachers[top1_a],
                    "top1_ada_sim": round(float(sim_ada_all[i, top1_a]), 4),
                    "top1_glt": teachers[top1_g],
                    "margin_ada": round(margin_a, 4),
                    "ref_head_path": _ref_head_for_teacher(gt_idx, embs_ada[i]),
                    "hard_score": round(hs, 3),
                }
            )
            filtered_embs.append(embs_ada[i])
    else:
        # 名单外高危路人：先做双模型女性下限预筛（彻底踢掉 0.10–0.25 的男优侧脸），再 DBSCAN 锁本人主簇 + 全库 < 0.62 安全闸门
        fem_idxs = [
            i for i in range(len(raw_faces))
            if (0.28 <= float(sim_ada_all[i].max()) < 0.62) and (0.28 <= float(sim_glt_all[i].max()) < 0.62)
        ]
        if not fem_idxs:
            keep_idxs = np.array([], dtype=np.int32)
        elif len(fem_idxs) >= 2:
            sub_embs = embs_ada[fem_idxs]
            labels = DBSCAN(eps=0.52, min_samples=2, metric="cosine").fit_predict(sub_embs)
            valid_lbls = [l for l in set(labels) if l != -1]
            if valid_lbls:
                main_lbl = max(valid_lbls, key=lambda l: int((labels == l).sum()))
                keep_idxs = np.array([fem_idxs[k] for k in np.where(labels == main_lbl)[0]], dtype=np.int32)
            else:
                keep_idxs = np.array(fem_idxs, dtype=np.int32)
        else:
            keep_idxs = np.array(fem_idxs, dtype=np.int32)

        if len(keep_idxs) > 0:
            centroid = l2_normalize(embs_ada[keep_idxs].mean(axis=0, keepdims=True), axis=1)[0]
            cluster_max_sim = float((centroid @ p_ada.T).max())
            if cluster_max_sim >= 0.62:
                safety_aborted = True
                print(f"  [安全熔断] {tid} 主簇与库内老师最高相似度 {cluster_max_sim:.4f} >= 0.62，疑似马甲重叠，已跳过！")
        else:
            cluster_max_sim = 0.0

        if not safety_aborted:
            for i in keep_idxs:
                top1_a = int(np.argmax(sim_ada_all[i]))
                max_sim_a = float(sim_ada_all[i, top1_a])
                top1_g = int(np.argmax(sim_glt_all[i]))
                max_sim_g = float(sim_glt_all[i, top1_g])
                if not (0.28 <= max_sim_a < 0.62 and 0.28 <= max_sim_g < 0.62):
                    continue
                rf = raw_faces[int(i)]
                tags = rf["metrics"].get("tags", [])
                hs = 0.0
                if rf["source_type"] == "preview_mp4":
                    hs += 1.5
                if 0.30 <= max_sim_a <= 0.58:
                    hs += 2.5 * (max_sim_a / 0.58)
                elif max_sim_a > 0.58:
                    hs += 2.0
                if "blur_hard" in tags or "blur_mid" in tags:
                    hs += 0.6
                if "side_face" in tags:
                    hs += 0.6

                filtered.append(
                    {
                        **rf,
                        "ada_sim": round(max_sim_a, 4),
                        "glt_sim": round(max_sim_g, 4),
                        "top1_ada": teachers[top1_a],
                        "top1_ada_sim": round(max_sim_a, 4),
                        "top1_glt": teachers[top1_g],
                        "margin_ada": 0.0,
                        "ref_head_path": _ref_head_for_teacher(top1_a, embs_ada[int(i)]),
                        "hard_score": round(hs, 3),
                    }
                )
                filtered_embs.append(embs_ada[int(i)])

    if safety_aborted or not filtered:
        status = "safety_aborted" if safety_aborted else "all_filtered"
        res = {
            "target_id": tid,
            "group": target["group"],
            "is_unknown": is_unk,
            "quota": quota,
            "num_candidates": 0,
            "cluster_max_sim": round(cluster_max_sim, 4),
            "status": status,
            "items": [],
        }
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        meta_out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return res

    emb_mat = np.vstack(filtered_embs)
    sel_idxs = _greedy_select(filtered, emb_mat, limit=keep_limit, max_per_code=2, cos_thresh=0.88, dh_thresh=6)

    # 清理旧文件再落盘
    img_dir = out_root / tid
    head_dir = out_root / "_heads" / tid
    for d in (img_dir, head_dir):
        if d.exists():
            for f in d.iterdir():
                if f.is_file():
                    f.unlink()
        d.mkdir(parents=True, exist_ok=True)

    saved_items: list[dict[str, Any]] = []
    for rank_i, idx in enumerate(sel_idxs, 1):
        it = filtered[idx]
        ck = code_key(it["code"])
        sid = f"{tid}__{ck}__{rank_i:02d}"
        png_path = img_dir / f"{sid}.png"
        head_path = head_dir / f"{sid}.jpg"
        sha = ""
        imwrite_unicode(png_path, it["aligned"])
        imwrite_unicode(head_path, it["head"], [cv2.IMWRITE_JPEG_QUALITY, 92])
        sha = p1_common.sha256_file(png_path)
        if sha in exclude_shas:
            png_path.unlink(missing_ok=True)
            head_path.unlink(missing_ok=True)
            continue

        cast_cnt = int(it.get("cast_count", 1))
        needs_eye = (
            (cast_cnt > 1)
            or (float(it["ada_sim"]) < 0.45 and not is_unk)
            or ((not is_unk) and (it["top1_ada"] != tid))
        )
        saved_items.append(
            {
                "sample_id": sid,
                "target_id": tid,
                "group": target["group"],
                "is_unknown": is_unk,
                "code": it["code"],
                "site": it["site"],
                "source_type": it["source_type"],
                "cast_count": cast_cnt,
                "needs_eye_check": bool(needs_eye),
                "rel_png": str(png_path.relative_to(out_root)).replace("\\", "/"),
                "rel_head": str(head_path.relative_to(out_root)).replace("\\", "/"),
                "ref_head_path": it["ref_head_path"],
                "sha256": sha,
                "dhash": it["dhash"],
                "ada_sim": it["ada_sim"],
                "glt_sim": it["glt_sim"],
                "top1_ada": it["top1_ada"],
                "top1_ada_sim": it["top1_ada_sim"],
                "top1_glt": it["top1_glt"],
                "margin_ada": it["margin_ada"],
                "hard_score": it["hard_score"],
                "tags": it["metrics"].get("tags", []),
                "lap_var": it["metrics"].get("lap_var", 0.0),
                "yaw": it["metrics"].get("yaw", 0.0),
            }
        )

    res = {
        "target_id": tid,
        "group": target["group"],
        "is_unknown": is_unk,
        "quota": quota,
        "exclude_codes_count": len(exclude_codes),
        "fresh_works": [w["code"] for w in works],
        "raw_faces_count": len(raw_faces),
        "filtered_count": len(filtered),
        "num_candidates": len(saved_items),
        "cluster_max_sim": round(cluster_max_sim, 4),
        "status": "ok" if len(saved_items) >= quota else "partial",
        "items": saved_items,
    }
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    mp4_cnt = sum(1 for x in saved_items if x["source_type"] == "preview_mp4")
    print(f"  [完成] {tid}: 终选 {len(saved_items)} 张 (mp4={mp4_cnt}, 剧照={len(saved_items)-mp4_cnt}, 状态={res['status']})")
    return res


def _load_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    # 微软雅黑 msyh.ttc 已实测同时完整覆盖简体中文与日文平/片假名，0 □ 缺字
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/meiryo.ttc",
        "C:/Windows/Fonts/YuGothM.ttc",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def generate_contact_sheets_from_items(
    out_root: Path,
    items: list[dict[str, Any]],
    prefix: str = "sheet",
    per_sheet: int = 16,
    header_label: str = "",
) -> list[Path]:
    """根据条目列表生成编号纯人头左右对照拼图（保留条目自带 global_id 编号）。"""
    if not items:
        return []

    sheets_dir = out_root / "contact_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    for old in sheets_dir.glob(f"{prefix}_*.png"):
        old.unlink(missing_ok=True)

    font_title = _load_cjk_font(20)
    font_main = _load_cjk_font(15)
    font_sub = _load_cjk_font(13)

    img_sz = 186
    card_pad = 10
    gap = 6
    text_h = 70
    card_w = card_pad * 2 + img_sz * 2 + gap
    card_h = card_pad * 2 + 24 + img_sz + 8 + text_h
    cols = 2
    margin = 18
    header_h = 54

    out_paths: list[Path] = []
    total_sheets = (len(items) + per_sheet - 1) // per_sheet
    lbl = header_label or "Kagami4Actress 地狱考卷 v2 纯人头对照"

    for s_idx in range(total_sheets):
        chunk = items[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        cw = margin * 2 + cols * card_w + (cols - 1) * 14
        ch = header_h + margin + rows * card_h + (rows - 1) * 14 + margin

        canvas = Image.new("RGB", (cw, ch), (15, 17, 24))
        draw = ImageDraw.Draw(canvas)
        first_id = int(chunk[0].get("global_id", s_idx * per_sheet + 1))
        last_id = int(chunk[-1].get("global_id", s_idx * per_sheet + len(chunk)))
        title_txt = f"{lbl} ({prefix}_{s_idx+1:02d}/{total_sheets:02d})  | #{first_id:03d}–#{last_id:03d}  | 共 {len(chunk)} 组"
        draw.text((margin, 14), title_txt, font=font_title, fill=(240, 244, 252))

        for local_i, it in enumerate(chunk):
            num = int(it.get("global_id", s_idx * per_sheet + local_i + 1))
            r_i = local_i // cols
            c_i = local_i % cols
            x0 = margin + c_i * (card_w + 14)
            y0 = header_h + margin + r_i * (card_h + 14)

            g_color = GROUP_COLORS.get(it["group"], (200, 200, 200))
            draw.rounded_rectangle([x0, y0, x0 + card_w, y0 + card_h], radius=10, fill=(25, 29, 41), outline=g_color, width=2)

            g_zh = GROUP_LABELS_ZH.get(it["group"], it["group"])
            src_tag = "MP4" if it["source_type"] == "preview_mp4" else "剧照"
            cast_tag = f" 多人({it.get('cast_count', 1)})" if int(it.get("cast_count", 1)) > 1 else ""
            draw.text((x0 + card_pad, y0 + 5), f"#{num:03d}  {it['target_id']}  [{g_zh}] {src_tag}{cast_tag}", font=font_main, fill=g_color)

            iy = y0 + card_pad + 24
            lx = x0 + card_pad
            rx = lx + img_sz + gap
            for px, p_str in [(lx, it["ref_head_path"]), (rx, str(out_root / it["rel_head"]))]:
                try:
                    im = Image.open(p_str).convert("RGB").resize((img_sz, img_sz), Image.Resampling.LANCZOS)
                except Exception:
                    im = Image.new("RGB", (img_sz, img_sz), (40, 40, 50))
                canvas.paste(im, (px, iy))

            left_lbl = "最像库内" if it["is_unknown"] else "底库参考"
            draw.rectangle([lx, iy, lx + 64, iy + 20], fill=(20, 24, 34))
            draw.text((lx + 5, iy + 2), left_lbl, font=font_sub, fill=(130, 225, 175) if not it["is_unknown"] else (255, 185, 95))
            draw.rectangle([rx, iy, rx + 64, iy + 20], fill=(20, 24, 34))
            draw.text((rx + 5, iy + 2), "新挖候选", font=font_sub, fill=(255, 140, 190))

            ty = iy + img_sz + 7
            tags_zh = "/".join(TAG_SHORT_ZH.get(t, t) for t in it.get("tags", [])) or "-"
            line1 = f"{it['code']} | Ada={it['ada_sim']:.3f} Glt={it['glt_sim']:.3f} | {tags_zh}"
            if it["is_unknown"]:
                line2 = f"最像库内: {it['top1_ada']} ({it['top1_ada_sim']:.3f})  [安全<0.62]"
            else:
                line2 = f"Top1(Ada): {it['top1_ada']} ({it['top1_ada_sim']:.3f}) | Glt:{it['top1_glt']}"
            draw.text((lx, ty), line1, font=font_sub, fill=(225, 232, 245))
            draw.text((lx, ty + 20), line2, font=font_sub, fill=(168, 180, 200))
            draw.text((lx, ty + 40), f"ID: {it['sample_id']} | hard={it['hard_score']:.1f}", font=font_sub, fill=(125, 138, 160))

        sheet_path = sheets_dir / f"{prefix}_{s_idx+1:02d}.png"
        canvas.save(str(sheet_path))
        out_paths.append(sheet_path)
        print(f"已生成纯人头对照拼图: {sheet_path} ({len(chunk)} 组)")

    return out_paths


def generate_contact_sheets(
    out_root: Path,
    results: list[dict[str, Any]],
    prefix: str = "sheet",
    per_sheet: int = 16,
) -> list[Path]:
    all_items: list[dict[str, Any]] = []
    for r in results:
        all_items.extend(r.get("items", []))
    for i, it in enumerate(all_items, 1):
        it["global_id"] = i
    return generate_contact_sheets_from_items(out_root, all_items, prefix=prefix, per_sheet=per_sheet)


def generate_review_html(out_root: Path, all_items: list[dict[str, Any]]) -> Path:
    """生成仅展示 256x256 纯人头的本地 HTML 审阅画廊 review_v2.html。"""
    cards: list[str] = []
    for it in all_items:
        ref_rel = os.path.relpath(it["ref_head_path"], out_root).replace("\\", "/")
        cand_rel = it["rel_head"].replace("\\", "/")
        g_zh = GROUP_LABELS_ZH.get(it["group"], it["group"])
        flag = "eye" if it.get("needs_eye_check") else "ok"
        flag_badge = "<span class='b-eye'>需复核</span>" if flag == "eye" else "<span class='b-ok'>高稳</span>"
        src_badge = "MP4" if it["source_type"] == "preview_mp4" else "剧照"
        tags_str = "/".join(TAG_SHORT_ZH.get(t, t) for t in it.get("tags", [])) or "-"
        cards.append(
            f"""
            <article class="card" data-group="{html_lib.escape(it['group'])}" data-flag="{flag}" data-q="{html_lib.escape((it['target_id']+' '+it['code']+' '+it['top1_ada']).lower())}">
              <div class="hd"><b>#{it['global_id']:03d} {html_lib.escape(it['target_id'])}</b> <span>{html_lib.escape(g_zh)} · {src_badge} {flag_badge}</span></div>
              <div class="pair">
                <div><img src="{html_lib.escape(ref_rel)}" loading="lazy"><small>参考/最像</small></div>
                <div><img src="{html_lib.escape(cand_rel)}" loading="lazy"><small>新挖候选</small></div>
              </div>
              <div class="meta">{html_lib.escape(it['code'])} | Ada={it['ada_sim']:.3f} Glt={it['glt_sim']:.3f} | {html_lib.escape(tags_str)}<br>Top1: {html_lib.escape(it['top1_ada'])} ({it['top1_ada_sim']:.3f}) | cast={it.get('cast_count',1)}</div>
            </article>
            """
        )
    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Kagami4Actress · 地狱考卷 v2 纯人头全量审阅</title>
  <style>
    body {{ margin:0; padding:20px 26px; background:#0e1017; color:#e8ecf5; font-family:"Segoe UI","Microsoft YaHei",sans-serif; }}
    .bar {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:16px; align-items:center; }}
    input {{ background:#171b26; border:1px solid #2b3246; color:#fff; padding:7px 12px; border-radius:8px; width:260px; }}
    button {{ background:#171b26; border:1px solid #2b3246; color:#d8dfee; padding:6px 12px; border-radius:8px; cursor:pointer; }}
    button.on {{ border-color:#ff7eb6; color:#ff7eb6; }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(330px, 1fr)); gap:12px; }}
    .card {{ background:#171b26; border:1px solid #2b3246; border-radius:10px; padding:10px; }}
    .hd {{ display:flex; justify-content:space-between; font-size:12px; margin-bottom:8px; gap:6px; }}
    .b-eye {{ background:#ff5d73; color:#fff; padding:1px 5px; border-radius:4px; font-size:11px; }}
    .b-ok {{ background:#3ddc97; color:#0e1017; padding:1px 5px; border-radius:4px; font-size:11px; }}
    .pair {{ display:grid; grid-template-columns:1fr 1fr; gap:6px; }}
    .pair img {{ width:100%; aspect-ratio:1/1; object-fit:cover; border-radius:6px; display:block; }}
    .pair small {{ display:block; text-align:center; font-size:11px; color:#95a0b8; margin-top:2px; }}
    .meta {{ margin-top:6px; font-size:11px; color:#aeb8cc; line-height:1.45; }}
  </style>
</head>
<body>
  <h2 style="margin:0 0 10px">Kagami4Actress · 地狱考卷 v2 纯人头全量审阅（共 {len(all_items)} 张）</h2>
  <div class="bar">
    <input id="q" placeholder="搜老师/番号..." oninput="flt()">
    <button class="on" onclick="sm('all',this)">全部 ({len(all_items)})</button>
    <button onclick="sm('eye',this)">仅需复核</button>
    <button onclick="sm('lookalike',this)">撞脸修罗</button>
    <button onclick="sm('cross_era',this)">跨年代妆</button>
    <button onclick="sm('low_shot',this)">长尾少图</button>
    <button onclick="sm('hard_video',this)">高难视频</button>
    <button onclick="sm('unknown_hard',this)">高危路人</button>
  </div>
  <div class="grid">{''.join(cards)}</div>
  <script>
    let mode='all';
    function sm(m,b){{mode=m;document.querySelectorAll('button').forEach(x=>x.classList.remove('on'));b.classList.add('on');flt();}}
    function flt(){{
      const q=(document.getElementById('q').value||'').trim().toLowerCase();
      document.querySelectorAll('.card').forEach(el=>{{
        const g=el.dataset.group, f=el.dataset.flag, s=el.dataset.q;
        let ok=!q||s.includes(q);
        if(ok && mode==='eye') ok=(f==='eye');
        else if(ok && mode!=='all') ok=(g===mode);
        el.style.display=ok?'':'none';
      }});
    }}
  </script>
</body>
</html>"""
    out_html = out_root / "review_v2.html"
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def _run_batch_concurrent(
    targets: list[dict[str, Any]],
    fetch_mod: Any,
    face_app: Any,
    ada_model: torch.nn.Module,
    glint_model: Any,
    device: torch.device,
    gpu_lock: threading.Lock,
    g_index: dict[str, Any],
    clean_root: Path,
    cand_root: Path,
    out_root: Path,
    resume: bool,
    workers: int,
    label: str = "主清单",
) -> list[dict[str, Any]]:
    if not targets:
        return []
    ordered: dict[str, dict[str, Any]] = {}
    total = len(targets)

    def _worker(t: dict[str, Any]) -> dict[str, Any]:
        with httpx.Client(headers=fetch_mod.HEADERS, follow_redirects=True, timeout=20.0) as client:
            return mine_single_target(
                target=t,
                fetch_mod=fetch_mod,
                client=client,
                face_app=face_app,
                ada_model=ada_model,
                glint_model=glint_model,
                device=device,
                gpu_lock=gpu_lock,
                g_index=g_index,
                clean_root=clean_root,
                cand_root=cand_root,
                out_root=out_root,
                resume=resume,
            )

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        fut_map = {ex.submit(_worker, t): t for t in targets}
        for fut in as_completed(fut_map):
            t = fut_map[fut]
            done += 1
            try:
                res = fut.result()
            except Exception as exc:
                print(f"  [异常] {t['target_id']}: {exc}")
                res = {"target_id": t["target_id"], "group": t["group"], "is_unknown": t["is_unknown"], "quota": t["quota"], "num_candidates": 0, "status": "error", "items": []}
            ordered[t["target_id"]] = res
            if done % 10 == 0 or done == total:
                print(f"=== [{label}] 进度: {done}/{total} ===")

    return [ordered[t["target_id"]] for t in targets if t["target_id"] in ordered]


def main() -> int:
    parser = argparse.ArgumentParser(description="《地狱考卷 v2》Track A 定向筛难挖矿与对照拼图")
    parser.add_argument("--pilot", action="store_true", help="仅跑 5 位代表小样")
    parser.add_argument("--all", action="store_true", help="跑全部 100 位目标（含选项 A 自动替补）")
    parser.add_argument("--targets", type=str, default="", help="逗号分隔指定 target_id 列表")
    parser.add_argument("--resume", action="store_true", help="跳过已完成且达标的目标")
    parser.add_argument("--workers", type=int, default=4, help="并发抓取线程数")
    parser.add_argument("--per-sheet", type=int, default=16, help="每张对照拼图最多容纳的组数")
    args = parser.parse_args()

    cfg = p1_common.load_project_config()
    clean_root = WORKSPACE / cfg["paths"]["raw_faces_clean_dir"]
    cand_root = WORKSPACE / cfg["paths"].get("raw_faces_candidates_dir", "data/raw_faces_candidates")
    out_root = WORKSPACE / "data" / "val_v2_candidates"
    targets_json = WORKSPACE / "configs" / "val_v2_targets.json"
    t_cfg = json.loads(targets_json.read_text(encoding="utf-8"))
    all_targets: list[dict[str, Any]] = t_cfg["targets"]

    if args.targets.strip():
        wanted = {x.strip() for x in args.targets.split(",") if x.strip()}
        run_targets = [t for t in all_targets if t["target_id"] in wanted]
        prefix = "custom_sheet"
    elif args.all:
        run_targets = all_targets
        prefix = "sheet"
    else:
        pilot_set = set(t_cfg["pilot_targets"])
        run_targets = [t for t in all_targets if t["target_id"] in pilot_set]
        prefix = "pilot_sheet"

    if not run_targets:
        print("未匹配到任何目标！")
        return 1

    print(f"启动 Track A 定向筛难挖矿: {len(run_targets)} 位目标 (workers={args.workers}, prefix={prefix})")
    fetch_mod = load_fetch_module()
    g_index = load_gallery_index(clean_root)
    print(f"底库索引就绪: {len(g_index['teachers'])} 位老师 / {len(g_index['gallery_paths'])} 张净图（参考头已预计算）")

    face_app = p1_common.load_face_app(det_size=(640, 640))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ada_ckpt = WORKSPACE / cfg["paths"].get(
        "adaface_ir101_ckpt", "models/adaface_ir101_webface12m/pretrained_model/model.pt"
    )
    ada_model = adaface_backbone.load_adaface_backbone(ada_ckpt, arch="ir101", device=device)

    import insightface

    glint_path = WORKSPACE / cfg["paths"].get(
        "glintr100_onnx", "models/insightface/models/antelopev2/glintr100.onnx"
    )
    glint_model = insightface.model_zoo.get_model(
        str(glint_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    glint_model.prepare(ctx_id=0)
    gpu_lock = threading.Lock()

    results = _run_batch_concurrent(
        run_targets, fetch_mod, face_app, ada_model, glint_model, device, gpu_lock,
        g_index, clean_root, cand_root, out_root, args.resume, args.workers, label="主清单",
    )

    backup_logs: list[str] = []
    # 选项 A 自动替补（仅全量模式）
    if args.all:
        valid_low = sum(1 for r in results if r["group"] == "low_shot" and r.get("num_candidates", 0) >= 1)
        if valid_low < 15:
            need_low = 15 - valid_low
            print(f"\n[选项 A 替补] low_shot 有效 {valid_low}/15，开始从 low_shot_backup 补齐 {need_low} 位...")
            for bk in t_cfg.get("low_shot_backup", []):
                if valid_low >= 15:
                    break
                with httpx.Client(headers=fetch_mod.HEADERS, follow_redirects=True, timeout=20.0) as client:
                    res = mine_single_target(
                        bk, fetch_mod, client, face_app, ada_model, glint_model, device, gpu_lock,
                        g_index, clean_root, cand_root, out_root, args.resume,
                    )
                if res.get("num_candidates", 0) >= 1:
                    results.append(res)
                    valid_low += 1
                    backup_logs.append(f"low_shot +{bk['target_id']} ({res['num_candidates']}张)")

        valid_unk = sum(1 for r in results if r["group"] == "unknown_hard" and r.get("num_candidates", 0) >= 1)
        if valid_unk < 25:
            need_unk = 25 - valid_unk
            print(f"\n[选项 A 替补] unknown_hard 有效 {valid_unk}/25，开始从 unknown_hard_backup 补齐 {need_unk} 位...")
            for bk in t_cfg.get("unknown_hard_backup", []):
                if valid_unk >= 25:
                    break
                with httpx.Client(headers=fetch_mod.HEADERS, follow_redirects=True, timeout=20.0) as client:
                    res = mine_single_target(
                        bk, fetch_mod, client, face_app, ada_model, glint_model, device, gpu_lock,
                        g_index, clean_root, cand_root, out_root, args.resume,
                    )
                if res.get("num_candidates", 0) >= 1:
                    results.append(res)
                    valid_unk += 1
                    backup_logs.append(f"unknown_hard +{bk['target_id']} ({res['num_candidates']}张)")

    # 分配全局唯一编号 global_id（跳过 0 图目标），保存 candidates_index.json
    all_items: list[dict[str, Any]] = []
    for r in results:
        for it in r.get("items", []):
            it["global_id"] = len(all_items) + 1
            # 兼容旧 resume 元数据缺少 cast_count/needs_eye_check
            if "cast_count" not in it:
                it["cast_count"] = 1
            if "needs_eye_check" not in it:
                it["needs_eye_check"] = (
                    (not it["is_unknown"] and float(it["ada_sim"]) < 0.45)
                    or (not it["is_unknown"] and it["top1_ada"] != it["target_id"])
                )
            all_items.append(it)

    idx_path = out_root / "candidates_index.json"
    idx_path.write_text(json.dumps(all_items, ensure_ascii=False, indent=2), encoding="utf-8")

    # 1) 全量拼图
    sheets = generate_contact_sheets_from_items(out_root, all_items, prefix=prefix, per_sheet=args.per_sheet)

    # 2) 高优边界人工复核拼图（保留原始 global_id #XXX）
    priority_items = [it for it in all_items if it.get("needs_eye_check")]
    priority_sheets = generate_contact_sheets_from_items(
        out_root, priority_items, prefix="priority_check", per_sheet=16,
        header_label="Kagami4Actress v2 高优边界复核（低分/撞脸/多人作品）",
    )

    # 3) 25 位高危路人代表头总览（每人 1 张代表纯人头）
    seen_unk: set[str] = set()
    unk_reps: list[dict[str, Any]] = []
    for it in all_items:
        if it["is_unknown"] and it["target_id"] not in seen_unk:
            seen_unk.add(it["target_id"])
            unk_reps.append(it)
    unk_sheets = generate_contact_sheets_from_items(
        out_root, unk_reps, prefix="unknown_roster_check", per_sheet=16,
        header_label="Kagami4Actress v2 高危路人代表头核对（须非名单熟脸）",
    )

    # 4) 本地纯人头 HTML 审阅画廊
    review_html = generate_review_html(out_root, all_items)

    # 分组汇总统计
    group_stats: dict[str, dict[str, int]] = {}
    for r in results:
        g = r["group"]
        st = group_stats.setdefault(g, {"targets_total": 0, "targets_with_img": 0, "candidates": 0, "mp4": 0, "still": 0})
        st["targets_total"] += 1
        if r.get("num_candidates", 0) > 0:
            st["targets_with_img"] += 1
        st["candidates"] += r.get("num_candidates", 0)
        for it in r.get("items", []):
            if it["source_type"] == "preview_mp4":
                st["mp4"] += 1
            else:
                st["still"] += 1

    summary_path = out_root / f"{prefix}_summary.json"
    summary_obj = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "num_targets": len(results),
        "total_candidates": len(all_items),
        "priority_check_count": len(priority_items),
        "unknown_rep_count": len(unk_reps),
        "backup_logs": backup_logs,
        "group_stats": group_stats,
        "sheets": [str(p.relative_to(WORKSPACE)).replace("\\", "/") for p in sheets],
        "priority_sheets": [str(p.relative_to(WORKSPACE)).replace("\\", "/") for p in priority_sheets],
        "unknown_sheets": [str(p.relative_to(WORKSPACE)).replace("\\", "/") for p in unk_sheets],
        "review_html": str(review_html.relative_to(WORKSPACE)).replace("\\", "/"),
        "targets": [
            {
                "target_id": r["target_id"],
                "group": r["group"],
                "quota": r["quota"],
                "num_candidates": r.get("num_candidates", 0),
                "status": r.get("status"),
                "cluster_max_sim": r.get("cluster_max_sim", 0.0),
                "fresh_works": r.get("fresh_works", []),
            }
            for r in results
        ],
    }
    summary_path.write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=" * 64)
    print(
        f"汇总已保存: {summary_path} | 总候审={len(all_items)} 张 | 高优复核={len(priority_items)} 张 | "
        f"路人代表={len(unk_reps)} 位 | 拼图={len(sheets)}+{len(priority_sheets)}+{len(unk_sheets)}"
    )
    print(f"分组战报: {group_stats}")
    if backup_logs:
        print(f"替补补齐: {backup_logs}")
    print(f"本地纯人头画廊: {review_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
