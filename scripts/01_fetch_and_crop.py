"""Phase 2 纯在线官方高清预览片 + 官方剧照多源路由采集与对齐脚本。

严守项目红线：
1. 全面弃用本地影片抽帧，全部从公开厂牌官网、FANZA CDN、MGS、FALENO 等官方渠道采集；
2. 剧照全程仅在内存解码，高清预览 MP4 稀疏抽帧后立即删除临时文件（阅后即焚）；
3. 仅落盘 112x112 5 点仿射对齐纯人脸（aligned_112/）与 256x256 纯人头预览（heads/）；
4. 实时比对 val_manifest.json（SHA-256 与 64-bit dHash），严防《地狱考卷》泄露进训练集；
5. 内置每老师断点续传（done.json）、并发下载加速与礼貌随机延时防封。
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import cv2
import httpx
import numpy as np
from insightface.utils.face_align import norm_crop

try:
    from decord import VideoReader, cpu as decord_cpu
except Exception:
    VideoReader = None
    decord_cpu = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import (  # noqa: E402
    WORKSPACE,
    compute_face_metrics,
    crop_head_safe,
    dhash_112,
    load_face_app,
    load_project_config,
    load_roster,
    sha256_file,
)
from sources.swx_catalog_source import SwxClient  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

DEFAULT_PILOT_IDS = ["065", "035", "016", "093", "067"]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ja,zh-CN;q=0.9,en;q=0.8",
}

CA_WILL_SITES: dict[str, str] = {
    "S1": "https://s1s1s1.com",
    "MOODYZ": "https://moodyz.com",
    "IdeaPocket": "https://ideapocket.com",
    "kawaii*": "https://kawaiikawaii.jp",
    "Madonna": "https://www.madonna-av.com",
    "Attackers": "https://www.attackers.net",
    "アタッカーズ": "https://www.attackers.net",
    "PREMIUM": "https://www.premium-beauty.com",
    "プレミアム": "https://www.premium-beauty.com",
    "OPPAI": "https://www.oppai-av.com",
    "DAS!": "https://www.dasdas.jp",
    "Fitch": "https://www.fitch-av.com",
    "Wanz": "https://www.wanz-factory.com",
    "E-BODY": "https://av-e-body.com",
    "本中": "https://www.honnaka.jp",
    "Honnaka": "https://www.honnaka.jp",
}

WIKI_HEADERS = {
    "User-Agent": "Kagami4ActressBot/1.0 (https://localhost; research-face-dataset) httpx/0.27",
    "Accept-Language": "ja,en;q=0.8",
}
WIKI_SKIP_PREFIXES = {
    "ISBN", "ISSN", "JAN", "DVD", "CD", "HTTP", "HTML", "UTF", "JPEG", "MPEG",
    "URL", "PDF", "PNG", "GIF", "API", "NHK", "TBS", "BS", "CS", "TV", "FM", "AM",
    "SNS", "VIP", "FAQ", "ID", "NO", "VOL", "PART", "DISC", "TYPE", "VER",
    "ENTRY", "IMG", "CIMG", "PARTY", "UTC", "JST", "CMS", "SS",
}

COMPILATION_CODE_RE = re.compile(
    r"^(?:OFJE|MIZD|JUSD|IDBD|KABD|PBD|MKCK|CJOB|SIVR|IPVR|KAVR|MDVR|CAWDVR|PRVR|MIVR)",
    re.I,
)
COMPILATION_TITLE_RE = re.compile(r"(?:BEST|ベスト|総集編|4時間|8時間|12時間|16時間|コンプリート|Memorial)", re.I)
CODE_EXTRACT_RE = re.compile(r"\b([A-Z]{2,6})-(\d{2,5})\b", re.I)

_GPU_LOCK = threading.Lock()
_HOST_SEM_LOCK = threading.Lock()
_HOST_SEMS: dict[str, threading.Semaphore] = {}
_NET_STATE = threading.local()


def _host_sem(url: str, limit: int = 3) -> threading.Semaphore:
    host = urlparse(url).netloc.lower() or "default"
    with _HOST_SEM_LOCK:
        sem = _HOST_SEMS.get(host)
        if sem is None:
            sem = threading.Semaphore(limit)
            _HOST_SEMS[host] = sem
        return sem


def normalize_jp_name(name: str) -> str:
    return re.sub(r"[\s\u3000・･\-]+", "", html.unescape(name or "")).strip()


def teacher_name_variants(row: dict[str, str]) -> list[str]:
    names = [row.get("name_jp", "")]
    if row.get("aliases"):
        names.extend(re.split(r"[、,/（()）;；\s]+", row["aliases"]))
    out: list[str] = []
    for n in names:
        n = n.strip()
        if len(n) >= 2 and n not in out:
            out.append(n)
    return out


def hamming_dist_hex(hex_a: str, hex_b: str) -> int:
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def load_val_guard(val_root: Path) -> tuple[set[str], list[str]]:
    manifest_path = val_root / "val_manifest.json"
    if not manifest_path.exists():
        return set(), []
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    sha_set = {s["sha256"] for s in data.get("samples", []) if s.get("sha256")}
    dhashes = [s["dhash"] for s in data.get("samples", []) if s.get("dhash")]
    return sha_set, dhashes


def polite_sleep(min_s: float = 0.08, max_s: float = 0.25) -> None:
    time.sleep(random.uniform(min_s, max_s))


def spread_order(items: list[Any], limit: int) -> list[Any]:
    """跨年代均匀交错抽样：从首/尾/中端交替取样，保证前 max_works 个即覆盖全时期。"""
    n = len(items)
    if n <= 1:
        return list(items)
    # 先按均匀索引取最多 limit 个，再做中心展开交错（新/旧/中交替）
    k = min(n, limit)
    idxs = [int(i) for i in np.linspace(0, n - 1, num=k, dtype=int)]
    uniq_idxs = list(dict.fromkeys(idxs))
    interleaved: list[int] = []
    lo, hi = 0, len(uniq_idxs) - 1
    while lo <= hi:
        interleaved.append(uniq_idxs[lo])
        if lo != hi:
            interleaved.append(uniq_idxs[hi])
        mid = (lo + hi) // 2
        if mid not in (lo, hi):
            interleaved.append(uniq_idxs[mid])
        lo += 1
        hi -= 1
    seen: set[int] = set()
    out: list[Any] = []
    for idx in interleaved:
        if idx not in seen:
            seen.add(idx)
            out.append(items[idx])
    for idx in uniq_idxs:
        if idx not in seen:
            seen.add(idx)
            out.append(items[idx])
    return out


def safe_get(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    cookies: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
    retries: int = 1,
) -> httpx.Response | None:
    sem = _host_sem(url, 3)
    for attempt in range(retries + 1):
        try:
            with sem:
                resp = client.get(url, params=params, cookies=cookies, headers=headers)
            if hasattr(_NET_STATE, "ok"):
                _NET_STATE.ok += 1
            if resp.status_code == 200:
                return resp
            if resp.status_code in (403, 404, 410):
                return None
        except Exception:
            if hasattr(_NET_STATE, "err"):
                _NET_STATE.err += 1
        if attempt < retries:
            time.sleep(0.5 * (attempt + 1))
    return None


def code_to_dmm_cids(code: str) -> list[str]:
    m = re.match(r"^([A-Za-z]+)-?0*(\d+)$", code.strip())
    if not m:
        return []
    prefix = m.group(1).lower()
    num = m.group(2).zfill(5)
    base = f"{prefix}{num}"
    cands = [base]
    if prefix in {"stars", "start", "sdab", "sdde", "sdnm", "sdjs", "sdmm", "fsdss", "dldss", "fns"}:
        cands.insert(0, f"1{base}")
    elif prefix in {"abp", "abw", "abf"}:
        cands.append(f"118{base}")
    return cands


# ---------------------------------------------------------------------------
# 多源路由采集器
# ---------------------------------------------------------------------------


def fetch_cawill_works(
    client: httpx.Client,
    site_name: str,
    base_url: str,
    name_variants: list[str],
    max_works: int,
) -> list[dict[str, Any]]:
    norm_targets = {normalize_jp_name(n) for n in name_variants}
    actress_url = ""
    fallback_work_codes: list[str] = []

    for q in name_variants:
        polite_sleep()
        resp = safe_get(client, f"{base_url}/search/list", params={"keyword": q})
        if resp is None:
            continue
        for aid, aname in re.findall(r'href="[^"]*/actress/detail/(\d+)"[^>]*>([^<]+)<', resp.text):
            if normalize_jp_name(aname) in norm_targets:
                actress_url = f"{base_url}/actress/detail/{aid}"
                break
        if not actress_url:
            m_first = re.search(r"/actress/detail/(\d+)", resp.text)
            if m_first:
                cand_url = f"{base_url}/actress/detail/{m_first.group(1)}"
                polite_sleep()
                ra = safe_get(client, cand_url)
                if ra and any(nt in normalize_jp_name(ra.text[:8000]) for nt in norm_targets):
                    actress_url = cand_url
        if actress_url:
            break
        for c in re.findall(r"/works/detail/([a-zA-Z0-9_-]+)", resp.text):
            if c not in fallback_work_codes and not COMPILATION_CODE_RE.match(c):
                fallback_work_codes.append(c)

    era_buckets: list[list[str]] = []
    if actress_url:
        polite_sleep()
        r1 = safe_get(client, actress_url)
        if r1:
            p1_codes = [c for c in dict.fromkeys(re.findall(r"/works/detail/([a-zA-Z0-9_-]+)", r1.text)) if not COMPILATION_CODE_RE.match(c)]
            if p1_codes:
                era_buckets.append(p1_codes)
            pages = [int(p) for p in re.findall(r"[?&]page=(\d+)", r1.text)]
            max_page = max(pages) if pages else 1
            if max_page >= 2:
                mid_page = max(2, max_page // 2)
                for pg in sorted({mid_page, max_page}):
                    polite_sleep()
                    rp = safe_get(client, actress_url, params={"page": pg})
                    if rp:
                        pg_codes = [
                            c
                            for c in dict.fromkeys(re.findall(r"/works/detail/([a-zA-Z0-9_-]+)", rp.text))
                            if not COMPILATION_CODE_RE.match(c)
                        ]
                        if pg_codes:
                            era_buckets.append(pg_codes)
    elif fallback_work_codes:
        era_buckets.append(fallback_work_codes)

    if not era_buckets:
        return []

    # 从新/中/早各年代桶交替抽出作品编号
    probe_codes: list[str] = []
    max_len = max(len(b) for b in era_buckets)
    for i in range(max_len):
        for b in era_buckets:
            if i < len(b) and b[i] not in probe_codes:
                probe_codes.append(b[i])
        if len(probe_codes) >= max_works * 3:
            break
    probe_codes = probe_codes[: max_works * 3]

    works: list[dict[str, Any]] = []
    multi_fallback: list[dict[str, Any]] = []

    for code in probe_codes:
        if len(works) >= max_works:
            break
        polite_sleep()
        rw = safe_get(client, f"{base_url}/works/detail/{code}")
        if rw is None:
            continue
        title_m = re.search(r"<title>(.*?)</title>", rw.text, re.S | re.I)
        title_text = html.unescape(title_m.group(1)) if title_m else ""
        if COMPILATION_TITLE_RE.search(title_text):
            continue

        cast = [
            html.unescape(name).strip()
            for name in re.findall(r'class="c-tag[^"]*"[^>]*href="[^"]*/actress/detail/\d+"[^>]*>([^<]+)<', rw.text)
        ]
        cast = list(dict.fromkeys(cast))
        if cast and not any(normalize_jp_name(c) in norm_targets for c in cast):
            continue

        mp4s = list(dict.fromkeys(re.findall(r"https?://[^\"'<>\\\s]+\.mp4[^\"'<>\\\s]*", rw.text)))
        body_main = rw.text.split("おすすめ", 1)[0]
        raw_up = [
            u
            for u in re.findall(r"https://cdn\.up-timely\.com/image/[^\"'<>\\\s]+/content/\d+/[^\"'<>\\\s]+\.(?:jpg|jpeg)", body_main, re.I)
        ]
        # 只保留图片数量最多的主作品 content/{id} 目录，剔除侧边栏推荐作品缩略图
        if raw_up:
            id_counts: dict[str, int] = {}
            for u in raw_up:
                cid_part = u.split("/content/", 1)[1].split("/", 1)[0]
                id_counts[cid_part] = id_counts.get(cid_part, 0) + 1
            main_cid = max(id_counts, key=lambda k: id_counts[k])
            gallery = list(dict.fromkeys(u for u in raw_up if f"/content/{main_cid}/" in u))
        else:
            gallery = []

        cid_m = re.search(r"dmm\.co\.jp/digital/videoa/-/detail/=/cid=([a-z0-9_]+)", rw.text)
        if cid_m:
            cid = cid_m.group(1)
            if not mp4s:
                # 优先 _dm_w.mp4 (720p ~24MB) 兼顾清晰与极速下载，备选 _mhb_w.mp4
                mp4s.append(f"https://cc3001.dmm.co.jp/litevideo/freepv/{cid[0]}/{cid[:3]}/{cid}/{cid}_dm_w.mp4")
                mp4s.append(f"https://cc3001.dmm.co.jp/litevideo/freepv/{cid[0]}/{cid[:3]}/{cid}/{cid}_mhb_w.mp4")
            for idx in range(1, 13):
                gallery.append(f"https://pics.dmm.co.jp/digital/video/{cid}/{cid}jp-{idx}.jpg")

        if not mp4s and not gallery:
            continue

        item = {
            "code": code,
            "site": site_name,
            "cast_count": len(cast),
            "mp4_urls": mp4s[:2],
            "image_urls": gallery[:18],
        }
        if len(cast) <= 1:
            works.append(item)
        else:
            multi_fallback.append(item)

    while len(works) < max_works and multi_fallback:
        works.append(multi_fallback.pop(0))
    return works


def fetch_mgs_works(
    client: httpx.Client,
    name_variants: list[str],
    max_works: int,
) -> list[dict[str, Any]]:
    norm_targets = {normalize_jp_name(n) for n in name_variants}
    cookies = {"adc": "1"}
    raw_codes: list[str] = []

    for q in name_variants:
        for page in (1, 2):
            polite_sleep()
            resp = safe_get(
                client,
                "https://www.mgstage.com/search/cSearch.php",
                params={"search_word": q, "type": "top", "page": page},
                cookies=cookies,
            )
            if resp is None:
                break
            found = list(dict.fromkeys(re.findall(r"/product/product_detail/([^/]+)/", resp.text)))
            for c in found:
                if c not in raw_codes and not COMPILATION_CODE_RE.match(c):
                    raw_codes.append(c)
            if not found or len(raw_codes) >= 30:
                break
        if raw_codes:
            break

    if not raw_codes:
        return []

    probe_codes = spread_order(raw_codes, max_works * 3)
    works: list[dict[str, Any]] = []
    multi_fallback: list[dict[str, Any]] = []

    for code in probe_codes:
        if len(works) >= max_works:
            break
        polite_sleep()
        rp = safe_get(client, f"https://www.mgstage.com/product/product_detail/{code}/", cookies=cookies)
        if rp is None:
            continue
        title_m = re.search(r"<h1[^>]*>(.*?)</h1>", rp.text, re.S)
        title_text = html.unescape(re.sub(r"<[^>]+>", "", title_m.group(1))) if title_m else ""
        if COMPILATION_TITLE_RE.search(title_text):
            continue

        actor_m = re.search(r"出演：</th>\s*<td[^>]*>(.*?)</td>", rp.text, re.S)
        cast: list[str] = []
        if actor_m:
            for raw_a in re.findall(r">([^<]+)</a>", actor_m.group(1)):
                cleaned = html.unescape(raw_a).strip()
                if cleaned and "他" not in cleaned:
                    cast.append(cleaned)
        if cast and not any(normalize_jp_name(c) in norm_targets for c in cast):
            continue

        gallery = list(dict.fromkeys(re.findall(r"https://image\.mgstage\.com/images/[^\"'\s]+/cap_e_\d+_[^\"'\s]+\.jpg", rp.text)))
        mp4_urls: list[str] = []
        pid_m = re.search(r"sampleplayer\.html/([0-9a-f-]{20,})", rp.text)
        if pid_m:
            pid = pid_m.group(1)
            polite_sleep()
            rm = safe_get(
                client,
                "https://www.mgstage.com/sampleplayer/sampleRespons.php",
                params={"pid": pid},
                cookies=cookies,
            )
            if rm:
                try:
                    stream_url = rm.json().get("url", "")
                    if ".ism" in stream_url:
                        mp4_urls.append(stream_url.split(".ism")[0] + ".mp4")
                except Exception:
                    pass

        if not mp4_urls and not gallery:
            continue

        item = {
            "code": code,
            "site": "MGS",
            "cast_count": len(cast),
            "mp4_urls": mp4_urls[:1],
            "image_urls": gallery[:16],
        }
        if len(cast) <= 1:
            works.append(item)
        else:
            multi_fallback.append(item)

    while len(works) < max_works and multi_fallback:
        works.append(multi_fallback.pop(0))
    return works


def build_faleno_index(client: httpx.Client) -> dict[str, list[tuple[str, str]]]:
    index: dict[str, list[tuple[str, str]]] = {}
    for site_name, list_url in [
        ("FALENO", "https://faleno.jp/top/actress/"),
        ("DAHLIA", "https://dahlia-av.jp/actress/"),
    ]:
        polite_sleep()
        r = safe_get(client, list_url)
        if r is None:
            continue
        pairs = re.findall(r'<a[^>]+href="(https://[^"]+/actress/[^"]+)"[^>]*>.*?alt="([^"]+)"', r.text, re.S)
        for url, name in pairs:
            norm = normalize_jp_name(name)
            if norm:
                index.setdefault(norm, []).append((site_name, url))
    return index


def fetch_faleno_works(
    client: httpx.Client,
    faleno_index: dict[str, list[tuple[str, str]]],
    name_variants: list[str],
    max_works: int,
) -> list[dict[str, Any]]:
    matched_urls: list[tuple[str, str]] = []
    for n in name_variants:
        matched_urls.extend(faleno_index.get(normalize_jp_name(n), []))
    if not matched_urls:
        return []

    work_entries: list[tuple[str, str]] = []
    for site_name, act_url in matched_urls:
        polite_sleep()
        ra = safe_get(client, act_url)
        if ra is None:
            continue
        for wurl in dict.fromkeys(re.findall(r'href="(https://[^"]+/works/[^"]+)"', ra.text)):
            if not any(u == wurl for _, u in work_entries):
                work_entries.append((site_name, wurl))

    if not work_entries:
        return []

    picked = spread_order(work_entries, max_works)[:max_works]
    works: list[dict[str, Any]] = []
    for site_name, wurl in picked:
        polite_sleep()
        rw = safe_get(client, wurl)
        if rw is None:
            continue
        slug = wurl.rstrip("/").rsplit("/", 1)[-1].upper()
        all_mp4 = list(dict.fromkeys(re.findall(r"https://cdn\.faleno\.net/[^\"'<>\s]+_PR\.mp4", rw.text)))
        slug_norm = re.sub(r"[^A-Z0-9]", "", slug)
        own_mp4 = [u for u in all_mp4 if slug_norm in re.sub(r"[^A-Z0-9]", "", u.upper())]
        mp4s = own_mp4 or all_mp4[:1]

        all_jpg = list(
            dict.fromkeys(
                u
                for u in re.findall(r"https://cdn\.faleno\.net/[^\"'<>\s]+_s_\d+\.(?:jpg|jpeg)", rw.text, re.I)
                if "-400x400" not in u
            )
        )
        own_jpg = [u for u in all_jpg if slug_norm in re.sub(r"[^A-Z0-9]", "", u.upper())]
        gallery = own_jpg or all_jpg[:12]
        if mp4s or gallery:
            works.append(
                {
                    "code": slug,
                    "site": site_name,
                    "cast_count": 1,
                    "mp4_urls": mp4s[:1],
                    "image_urls": gallery[:14],
                }
            )
    return works


def fetch_avwiki_fanza_works(
    client: httpx.Client,
    name_variants: list[str],
    max_works: int,
    exclude_codes: set[str],
) -> list[dict[str, Any]]:
    norm_targets = {normalize_jp_name(n) for n in name_variants}
    post_meta_re = re.compile(r'<ul\s+class="post-meta[^"]*"[^>]*>(.*?)</ul\s*>', re.S | re.I)
    actor_link_re = re.compile(r'<li\s+class="actress-name"[^>]*>.*?<a[^>]*>([^<]+)</a>', re.S | re.I)

    solo_codes: list[str] = []
    multi_codes: list[str] = []

    for q in name_variants:
        for page in (1, 2):
            polite_sleep()
            url = "https://av-wiki.net/" if page == 1 else f"https://av-wiki.net/page/{page}/"
            resp = safe_get(client, url, params={"s": q})
            if resp is None:
                break
            for block in post_meta_re.findall(resp.text):
                actors = [html.unescape(a).strip() for a in actor_link_re.findall(block)]
                if not any(normalize_jp_name(a) in norm_targets for a in actors):
                    continue
                for prefix, num in CODE_EXTRACT_RE.findall(block):
                    code = f"{prefix.upper()}-{num}"
                    ck = re.sub(r"[^A-Z0-9]", "", code.upper())
                    if ck in exclude_codes or code in exclude_codes or COMPILATION_CODE_RE.match(code):
                        continue
                    if len(actors) == 1:
                        if code not in solo_codes:
                            solo_codes.append(code)
                    elif code not in multi_codes:
                        multi_codes.append(code)
        if len(solo_codes) >= max_works * 2:
            break

    cand_codes = solo_codes or multi_codes
    if not cand_codes:
        return []

    picked_codes = spread_order(cand_codes, max_works)[:max_works]
    works: list[dict[str, Any]] = []
    for code in picked_codes:
        cids = code_to_dmm_cids(code)
        mp4s: list[str] = []
        gallery: list[str] = []
        for cid in cids:
            mp4s.append(f"https://cc3001.dmm.co.jp/litevideo/freepv/{cid[0]}/{cid[:3]}/{cid}/{cid}_dm_w.mp4")
            mp4s.append(f"https://cc3001.dmm.co.jp/litevideo/freepv/{cid[0]}/{cid[:3]}/{cid}/{cid}_mhb_w.mp4")
            for idx in range(1, 11):
                gallery.append(f"https://pics.dmm.co.jp/digital/video/{cid}/{cid}jp-{idx}.jpg")
            break
        works.append(
            {
                "code": code,
                "site": "AVWIKI+FANZA",
                "cast_count": 1 if code in solo_codes else 2,
                "mp4_urls": mp4s,
                "image_urls": gallery,
            }
        )
    return works


def fetch_jawiki_fanza_works(
    client: httpx.Client,
    name_variants: list[str],
    max_works: int,
    exclude_codes: set[str],
) -> list[dict[str, Any]]:
    """通过日文 Wikipedia 合规 API 提取引退/老牌女优词条中的作品番号与 DMM CID，直连 DMM CDN 补捞。"""
    cand_cids: list[tuple[str, list[str]]] = []
    seen_keys: set[str] = set(exclude_codes)

    def _add_code(code: str) -> None:
        ck = re.sub(r"[^A-Z0-9]", "", code.upper())
        if ck in seen_keys or COMPILATION_CODE_RE.match(code):
            return
        cids = code_to_dmm_cids(code)
        if not cids:
            return
        seen_keys.add(ck)
        cand_cids.append((code.upper(), cids))

    def _add_raw_cid(cid: str) -> None:
        cid_l = cid.lower().strip()
        if not re.match(r"^[a-z0-9]{5,18}$", cid_l):
            return
        ck = cid_l.upper()
        if ck in seen_keys or COMPILATION_CODE_RE.match(ck):
            return
        seen_keys.add(ck)
        cand_cids.append((ck, [cid_l]))

    for q in name_variants:
        polite_sleep(0.1, 0.25)
        resp = safe_get(
            client,
            "https://ja.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "titles": q,
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "redirects": "1",
                "format": "json",
            },
            headers=WIKI_HEADERS,
        )
        if resp is None:
            continue
        try:
            pages = resp.json().get("query", {}).get("pages", {})
        except Exception:
            continue
        text = ""
        for p in pages.values():
            revs = p.get("revisions")
            if revs:
                text = revs[0].get("slots", {}).get("main", {}).get("*", "")
                break
        if not text:
            continue

        for pref, num in CODE_EXTRACT_RE.findall(text):
            pref_u = pref.upper()
            if pref_u in WIKI_SKIP_PREFIXES or len(num) < 3:
                continue
            _add_code(f"{pref_u}-{num}")
        for cid in re.findall(r"cid=([a-z0-9]{5,18})", text, re.I):
            _add_raw_cid(cid)
        if len(cand_cids) >= max_works * 2:
            break

    if not cand_cids:
        return []

    picked = spread_order(cand_cids, max_works)[:max_works]
    works: list[dict[str, Any]] = []
    for code, cids in picked:
        mp4s: list[str] = []
        gallery: list[str] = []
        for cid in cids[:2]:
            mp4s.append(f"https://cc3001.dmm.co.jp/litevideo/freepv/{cid[0]}/{cid[:3]}/{cid}/{cid}_dm_w.mp4")
            mp4s.append(f"https://cc3001.dmm.co.jp/litevideo/freepv/{cid[0]}/{cid[:3]}/{cid}/{cid}_mhb_w.mp4")
            for idx in range(1, 11):
                gallery.append(f"https://pics.dmm.co.jp/digital/video/{cid}/{cid}jp-{idx}.jpg")
        works.append(
            {
                "code": code,
                "site": "JAWIKI+FANZA",
                "cast_count": 1,
                "mp4_urls": mp4s[:2],
                "image_urls": gallery[:16],
            }
        )
    return works


_JT_SKIP_CID_RE = re.compile(
    r"(?:vr\d+|sivr|ipvr|kavr|mdvr|prvr|mivr|ofje|mizd|idbd|kabd|pbd|jusd|mkck|cjob|rebd|bban)",
    re.I,
)
_JT_CAST_BLOCK_RE = re.compile(r"出演者：</span>(.*?)</p>", re.S)
_JT_CAST_LINK_RE = re.compile(r'href="(/ja/casts/[^"]+)"[^>]*>([^<]+)<')
_JT_MP4_RE = re.compile(
    r"https://(?:cc3001\.dmm\.co\.jp|media\.javtrailers\.com)/litevideo/freepv/[^\"'<>\s\\]+\.mp4",
    re.I,
)
_JT_HLS_RE = re.compile(
    r"https://(?:cc3001\.dmm\.co\.jp|media\.javtrailers\.com)/hlsvideo/freepv/([a-z0-9]+)/([a-z0-9]+)/([a-z0-9_]+)/playlist\.m3u8",
    re.I,
)


def fetch_javtrailers_works(
    client: httpx.Client,
    name_variants: list[str],
    max_works: int,
    exclude_codes: set[str],
) -> list[dict[str, Any]]:
    """通过 javtrailers.com /ja/ 精准解析出演者区块与专属演员页，直取 DMM CDN 剧照与预览 MP4。"""
    norm_targets = {normalize_jp_name(n) for n in name_variants if normalize_jp_name(n)}
    if not norm_targets:
        return []

    def _cid_key(cid: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", cid.upper())

    def _parse_video_page(text: str) -> tuple[list[tuple[str, str]], str, list[str]]:
        title_m = re.search(r"<title>(.*?)</title>", text, re.S | re.I)
        title_text = html.unescape(title_m.group(1)) if title_m else ""
        cast_pairs: list[tuple[str, str]] = []
        block_m = _JT_CAST_BLOCK_RE.search(text)
        if block_m:
            seen_href: set[str] = set()
            for href, raw_name in _JT_CAST_LINK_RE.findall(block_m.group(1)):
                if href in seen_href:
                    continue
                seen_href.add(href)
                cname = html.unescape(raw_name).strip()
                if cname:
                    cast_pairs.append((href, cname))
        raw_mp4s = list(dict.fromkeys(m.replace("\\/", "/") for m in _JT_MP4_RE.findall(text)))
        for p1, p2, hcid in _JT_HLS_RE.findall(text):
            for suffix in ("_dm_w.mp4", "_mhb_w.mp4"):
                cand_u = f"https://cc3001.dmm.co.jp/litevideo/freepv/{p1}/{p2}/{hcid}/{hcid}{suffix}"
                if cand_u not in raw_mp4s:
                    raw_mp4s.append(cand_u)
        dmm_mp4s = [u for u in raw_mp4s if "cc3001.dmm.co.jp" in u]
        jt_mp4s = [u for u in raw_mp4s if "cc3001.dmm.co.jp" not in u]
        return cast_pairs, title_text, (dmm_mp4s + jt_mp4s)

    def _extract_cids(text: str) -> list[str]:
        out: list[str] = []
        for cid in re.findall(r'href="/ja/video/([a-z0-9_]+)"', text, re.I):
            cid_l = cid.lower()
            if cid_l not in out and not COMPILATION_CODE_RE.match(cid_l) and not _JT_SKIP_CID_RE.search(cid_l):
                out.append(cid_l)
        return out

    search_cids: list[str] = []
    for q in name_variants:
        polite_sleep(0.1, 0.25)
        resp = safe_get(client, f"https://javtrailers.com/ja/search/{quote(q)}")
        if resp is None:
            continue
        for cid in _extract_cids(resp.text):
            if cid not in search_cids:
                search_cids.append(cid)
        if len(search_cids) >= 24:
            break

    if not search_cids:
        return []

    cached_pages: dict[str, str] = {}
    cast_page_url = ""
    verified_search_cids: list[str] = []

    for cid in search_cids[:10]:
        polite_sleep(0.08, 0.2)
        rv = safe_get(client, f"https://javtrailers.com/ja/video/{cid}")
        if rv is None:
            continue
        cached_pages[cid] = rv.text
        cast_pairs, _, _ = _parse_video_page(rv.text)
        matched_href = ""
        for href, cname in cast_pairs:
            if normalize_jp_name(cname) in norm_targets:
                matched_href = href
                break
        if matched_href:
            verified_search_cids.append(cid)
            if not cast_page_url:
                cast_page_url = f"https://javtrailers.com{matched_href}"
                break

    era_buckets: list[list[str]] = []
    if cast_page_url:
        polite_sleep(0.1, 0.22)
        r1 = safe_get(client, cast_page_url)
        if r1 is not None:
            p1_cids = _extract_cids(r1.text)
            if p1_cids:
                era_buckets.append(p1_cids)
            pages = [int(p) for p in re.findall(r"[?&]page=(\d+)", r1.text)]
            max_page = max(pages) if pages else 1
            if max_page >= 2:
                mid_page = max(2, max_page // 2)
                for pg in sorted({mid_page, max_page}):
                    polite_sleep(0.1, 0.22)
                    rp = safe_get(client, cast_page_url, params={"page": pg})
                    if rp is not None:
                        pg_cids = _extract_cids(rp.text)
                        if pg_cids:
                            era_buckets.append(pg_cids)

    probe_cids: list[str] = []
    if era_buckets:
        max_len = max(len(b) for b in era_buckets)
        for i in range(max_len):
            for b in era_buckets:
                if i < len(b):
                    cid = b[i]
                    if cid not in probe_cids and _cid_key(cid) not in exclude_codes:
                        probe_cids.append(cid)
            if len(probe_cids) >= max_works * 3:
                break
    for cid in verified_search_cids + search_cids:
        if len(probe_cids) >= max_works * 3:
            break
        if cid not in probe_cids and _cid_key(cid) not in exclude_codes:
            probe_cids.append(cid)

    works: list[dict[str, Any]] = []
    multi_fallback: list[dict[str, Any]] = []

    for cid in probe_cids[: max_works * 3]:
        if len(works) >= max_works:
            break
        page_text = cached_pages.get(cid)
        if page_text is None:
            polite_sleep(0.08, 0.22)
            rv = safe_get(client, f"https://javtrailers.com/ja/video/{cid}")
            if rv is None:
                continue
            page_text = rv.text

        cast_pairs, title_text, mp4s = _parse_video_page(page_text)
        if COMPILATION_TITLE_RE.search(title_text):
            continue
        cast_names = [cname for _, cname in cast_pairs]
        if not cast_names or not any(normalize_jp_name(c) in norm_targets for c in cast_names):
            continue

        # 同时兼容 jp-{i}.jpg（高清放大图）与 -{i}.jpg（HTML 实测直出），去重并保留最多 24 张
        html_pics = [
            u
            for u in dict.fromkeys(re.findall(r"https://pics\.dmm\.co\.jp/digital/video/[^\"'<>\s\\]+\.jpg", page_text, re.I))
            if f"/{cid}/" in u.lower() and not u.lower().endswith(("ps.jpg", "pt.jpg"))
        ]
        jp_pics = [f"https://pics.dmm.co.jp/digital/video/{cid}/{cid}jp-{i}.jpg" for i in range(1, 13)]
        gallery = list(dict.fromkeys(jp_pics + html_pics))

        item = {
            "code": cid.upper(),
            "site": "JAVTRAILERS+FANZA",
            "cast_count": len(cast_names),
            "mp4_urls": mp4s[:3],
            "image_urls": gallery[:22],
        }
        if len(cast_names) == 1:
            works.append(item)
        else:
            multi_fallback.append(item)

    while len(works) < max_works and multi_fallback:
        works.append(multi_fallback.pop(0))
    return works


# ---------------------------------------------------------------------------
# 人脸提取与安全落盘（阅后即焚 + 并发提速）
# ---------------------------------------------------------------------------


def process_frame_faces(
    frame_bgr: np.ndarray,
    face_app: Any,
    source_meta: dict[str, Any],
    teacher_dir: Path,
    val_sha_set: set[str],
    val_dhashes: list[str],
    seen_dhashes: list[str],
    saved_records: list[dict[str, Any]],
    saved_embeddings: list[np.ndarray],
    max_candidates: int,
) -> int:
    if len(saved_records) >= max_candidates:
        return 0
    with _GPU_LOCK:
        faces = face_app.get(frame_bgr)
    if not faces:
        return 0

    added = 0
    aligned_dir = teacher_dir / "aligned_112"
    heads_dir = teacher_dir / "heads"

    for face in faces:
        if len(saved_records) >= max_candidates:
            break
        if getattr(face, "gender", None) is not None and int(face.gender) != 0:
            continue
        if float(face.det_score) < 0.75:
            continue
        metrics = compute_face_metrics(frame_bgr, face)
        if metrics["min_side"] < 80 or metrics["lap_var"] < 55.0:
            continue
        if abs(metrics["yaw"]) > 55.0:
            continue

        aligned_bgr = norm_crop(frame_bgr, face.kps, image_size=112)
        dh = dhash_112(aligned_bgr)

        if any(hamming_dist_hex(dh, vh) <= 4 for vh in val_dhashes):
            continue
        if any(hamming_dist_hex(dh, sh) <= 2 for sh in seen_dhashes):
            continue

        idx = len(saved_records) + 1
        sample_id = f"{source_meta['code']}_{source_meta['source_type']}_{idx:04d}"
        while (aligned_dir / f"{sample_id}.png").exists() or (heads_dir / f"{sample_id}.jpg").exists():
            idx += 1
            sample_id = f"{source_meta['code']}_{source_meta['source_type']}_{idx:04d}"
        aligned_path = aligned_dir / f"{sample_id}.png"
        head_path = heads_dir / f"{sample_id}.jpg"

        ok_a, buf_a = cv2.imencode(".png", aligned_bgr)
        if not ok_a:
            continue
        aligned_path.write_bytes(buf_a.tobytes())

        f_sha = sha256_file(aligned_path)
        if f_sha in val_sha_set:
            aligned_path.unlink(missing_ok=True)
            continue

        head_bgr = crop_head_safe(frame_bgr, face.bbox, out_size=256)
        ok_h, buf_h = cv2.imencode(".jpg", head_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok_h:
            aligned_path.unlink(missing_ok=True)
            continue
        head_path.write_bytes(buf_h.tobytes())

        emb = np.asarray(face.normed_embedding, dtype=np.float32)
        norm = float(np.linalg.norm(emb))
        if norm > 0:
            emb = emb / norm

        seen_dhashes.append(dh)
        saved_embeddings.append(emb)
        saved_records.append(
            {
                "sample_id": sample_id,
                "code": source_meta["code"],
                "site": source_meta["site"],
                "source_type": source_meta["source_type"],
                "aligned_rel": f"aligned_112/{sample_id}.png",
                "head_rel": f"heads/{sample_id}.jpg",
                "sha256": f_sha,
                "dhash": dh,
                "emb_idx": len(saved_embeddings) - 1,
                **metrics,
            }
        )
        added += 1
    return added


def _download_image_bytes(url: str) -> tuple[str, bytes | None]:
    req_headers = dict(HEADERS)
    if "healertanker.com" in url:
        req_headers["Referer"] = "https://manko.fun/"
    for attempt in range(2):
        try:
            with httpx.Client(timeout=10.0, follow_redirects=True, headers=req_headers) as c:
                resp = c.get(url)
                if resp.status_code == 200 and len(resp.content) >= 8000:
                    return url, resp.content
                if resp.status_code in (403, 404, 410):
                    return url, None
        except Exception:
            if attempt == 0:
                time.sleep(0.25)
    return url, None


def extract_from_gallery_urls(
    work: dict[str, Any],
    face_app: Any,
    teacher_dir: Path,
    val_sha_set: set[str],
    val_dhashes: list[str],
    seen_dhashes: list[str],
    saved_records: list[dict[str, Any]],
    saved_embeddings: list[np.ndarray],
    max_candidates: int,
) -> int:
    urls = work.get("image_urls", [])
    if not urls or len(saved_records) >= max_candidates:
        return 0

    raw_images: list[bytes] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_download_image_bytes, u) for u in urls]
        for fut in as_completed(futs):
            _, data = fut.result()
            if data is not None:
                raw_images.append(data)

    added = 0
    for raw in raw_images:
        if len(saved_records) >= max_candidates:
            break
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or min(img.shape[:2]) < 150:
            continue
        added += process_frame_faces(
            img,
            face_app,
            {"code": work["code"], "site": work["site"], "source_type": "gallery"},
            teacher_dir,
            val_sha_set,
            val_dhashes,
            seen_dhashes,
            saved_records,
            saved_embeddings,
            max_candidates,
        )
    return added


def _decode_video_frames(video_path: Path, frames_per_video: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    if VideoReader is not None and decord_cpu is not None:
        try:
            vr = VideoReader(str(video_path), ctx=decord_cpu(0))
            total = len(vr)
            fps = float(vr.get_avg_fps() or 25.0)
            if total >= 20:
                margin = max(int(fps * 4.0), int(total * 0.06)) if total > fps * 14 else (int(fps * 1.5) if total > fps * 6 else 0)
                start_f = margin
                end_f = max(start_f + 1, total - margin - 1)
                idxs = [int(i) for i in np.linspace(start_f, end_f, num=frames_per_video, dtype=int)]
                batch = vr.get_batch(idxs).asnumpy()
                for rgb in batch:
                    frames.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                return frames
        except Exception:
            frames.clear()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return frames
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if total >= 20:
            margin = max(int(fps * 4.0), int(total * 0.06)) if total > fps * 14 else (int(fps * 1.5) if total > fps * 6 else 0)
            start_f = margin
            end_f = max(start_f + 1, total - margin - 1)
            for fidx in np.linspace(start_f, end_f, num=frames_per_video, dtype=int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(frame)
    finally:
        cap.release()
    return frames


def extract_from_preview_mp4(
    client: httpx.Client,
    work: dict[str, Any],
    face_app: Any,
    teacher_dir: Path,
    val_sha_set: set[str],
    val_dhashes: list[str],
    seen_dhashes: list[str],
    saved_records: list[dict[str, Any]],
    saved_embeddings: list[np.ndarray],
    frames_per_video: int,
    max_candidates: int,
) -> int:
    if len(saved_records) >= max_candidates:
        return 0
    for mp4_url in work.get("mp4_urls", []):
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
                    downloaded = 0
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        downloaded += len(chunk)
                        if downloaded > 80 * 1024 * 1024:
                            raise RuntimeError("预览视频超过 80MB 体积上限")
                        tf.write(chunk)

            if downloaded < 100_000:
                continue

            decoded_frames = _decode_video_frames(tmp_path, frames_per_video)
            added = 0
            for frame in decoded_frames:
                if len(saved_records) >= max_candidates:
                    break
                added += process_frame_faces(
                    frame,
                    face_app,
                    {"code": work["code"], "site": work["site"], "source_type": "preview_mp4"},
                    teacher_dir,
                    val_sha_set,
                    val_dhashes,
                    seen_dhashes,
                    saved_records,
                    saved_embeddings,
                    max_candidates,
                )
            return added
        except Exception:
            continue
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
    return 0


def build_route_plan(studio_hint: str) -> list[str]:
    hints = [h.strip() for h in re.split(r"[;,/、\s]+", studio_hint or "") if h.strip()]
    plan: list[str] = []
    for h in hints:
        if h in CA_WILL_SITES and h not in plan:
            plan.append(h)
        elif h.upper() in ("PRESTIGE", "SOD", "MGS") and "MGS" not in plan:
            plan.append("MGS")
        elif h.upper() in ("FALENO", "DAHLIA") and "FALENO" not in plan:
            plan.append("FALENO")

    for default_route in [
        "FALENO", "S1", "MOODYZ", "IdeaPocket", "kawaii*", "Madonna", "MGS",
        "本中", "Attackers", "E-BODY", "PREMIUM", "Wanz", "DAS!", "Fitch", "OPPAI",
    ]:
        if default_route not in plan:
            plan.append(default_route)
    return plan


def process_teacher(
    row: dict[str, str],
    faleno_index: dict[str, list[tuple[str, str]]],
    face_app: Any,
    out_root: Path,
    val_sha_set: set[str],
    val_dhashes: list[str],
    max_works: int,
    max_mp4s: int,
    frames_per_video: int,
    max_candidates: int,
    min_candidates: int,
    force: bool,
    topup: bool = False,
    source_mode: str = "official",
    swx_client: SwxClient | None = None,
    swx_max_works: int = 24,
) -> dict[str, Any]:
    folder = row["folder"]
    teacher_dir = out_root / folder
    done_file = teacher_dir / "done.json"
    prev_info: dict[str, Any] = {}
    if done_file.exists():
        try:
            prev_info = json.loads(done_file.read_text(encoding="utf-8"))
        except Exception:
            prev_info = {}

    if done_file.exists() and not force and not topup:
        print(f"[跳过已完成] {folder}: {prev_info.get('num_candidates', 0)} 张候选")
        return prev_info

    if topup and done_file.exists() and not force and int(prev_info.get("num_candidates", 0)) >= min_candidates:
        print(f"[跳过已达标] {folder}: {prev_info.get('num_candidates', 0)} 张候选 (>= {min_candidates})")
        return prev_info

    if force and not topup and teacher_dir.exists():
        for sub in ("aligned_112", "heads"):
            sub_dir = teacher_dir / sub
            if sub_dir.exists():
                for f in sub_dir.iterdir():
                    f.unlink(missing_ok=True)
        for fn in ("metadata.jsonl", "embeddings.npy", "done.json"):
            (teacher_dir / fn).unlink(missing_ok=True)
        prev_info = {}

    (teacher_dir / "aligned_112").mkdir(parents=True, exist_ok=True)
    (teacher_dir / "heads").mkdir(parents=True, exist_ok=True)

    variants = teacher_name_variants(row)
    route_plan = build_route_plan(row.get("studio_hint", ""))

    collected_works: list[dict[str, Any]] = []
    seen_codes: set[str] = set()
    used_routes: set[str] = set()
    saved_records: list[dict[str, Any]] = []
    saved_embeddings: list[np.ndarray] = []
    seen_dhashes: list[str] = []
    prev_work_codes: list[str] = list(prev_info.get("work_codes", []))
    prev_sites_used: list[str] = list(prev_info.get("sites_used", []))

    def _code_key(c: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", c.upper())

    if topup and teacher_dir.exists():
        meta_path_old = teacher_dir / "metadata.jsonl"
        emb_path_old = teacher_dir / "embeddings.npy"
        if meta_path_old.exists() and emb_path_old.exists():
            try:
                old_embs = np.load(emb_path_old)
                old_recs: list[dict[str, Any]] = []
                with meta_path_old.open("r", encoding="utf-8") as mf:
                    for line in mf:
                        line = line.strip()
                        if line:
                            old_recs.append(json.loads(line))
                for rec in old_recs:
                    emb_i = int(rec.get("emb_idx", -1))
                    if not (0 <= emb_i < len(old_embs)):
                        continue
                    a_path = teacher_dir / rec.get("aligned_rel", "")
                    h_path = teacher_dir / rec.get("head_rel", "")
                    if not a_path.exists() or not h_path.exists():
                        continue
                    rec["emb_idx"] = len(saved_embeddings)
                    saved_records.append(rec)
                    saved_embeddings.append(np.asarray(old_embs[emb_i], dtype=np.float32))
                    if rec.get("dhash"):
                        seen_dhashes.append(rec["dhash"])
                    if rec.get("code"):
                        seen_codes.add(_code_key(rec["code"]))
            except Exception:
                pass
        for wc in prev_work_codes:
            seen_codes.add(_code_key(wc))

    initial_count = len(saved_records)

    def _fetch_from_route(route: str, limit: int) -> list[dict[str, Any]]:
        if route == "MGS":
            return fetch_mgs_works(client, variants, limit)
        if route == "FALENO":
            return fetch_faleno_works(client, faleno_index, variants, limit)
        if route in CA_WILL_SITES:
            return fetch_cawill_works(client, route, CA_WILL_SITES[route], variants, limit)
        return []

    _NET_STATE.ok = 0
    _NET_STATE.err = 0

    with httpx.Client(timeout=15.0, follow_redirects=True, headers=HEADERS) as client:
        mp4_downloads = 0

        def _ingest_work(w: dict[str, Any]) -> None:
            nonlocal mp4_downloads
            extract_from_gallery_urls(
                w,
                face_app,
                teacher_dir,
                val_sha_set,
                val_dhashes,
                seen_dhashes,
                saved_records,
                saved_embeddings,
                max_candidates,
            )
            if mp4_downloads < max_mp4s and w.get("mp4_urls"):
                mp4_downloads += 1
                extract_from_preview_mp4(
                    client,
                    w,
                    face_app,
                    teacher_dir,
                    val_sha_set,
                    val_dhashes,
                    seen_dhashes,
                    saved_records,
                    saved_embeddings,
                    frames_per_video,
                    max_candidates,
                )

        if source_mode in ("swx", "hybrid") and swx_client is not None:
            # V2 SWX 800px 剧照优先通道（自动跳过 seen_codes 已有番号，跨年代均匀抽样）
            swx_works = swx_client.fetch_works_for_pipeline(
                variants,
                limit=swx_max_works,
                seen_codes=seen_codes,
                max_pages=15,
                client=client,
            )
            for w in swx_works:
                if len(saved_records) >= max_candidates:
                    break
                ck = _code_key(w["code"])
                if ck in seen_codes:
                    continue
                seen_codes.add(ck)
                collected_works.append(w)
                _ingest_work(w)

        if source_mode == "swx":
            pass
        elif topup:
            # 增量补捞优先走 javtrailers.com + DMM CDN 精准补齐干净剧照与预览片
            if len(saved_records) < min_candidates:
                jt_works = fetch_javtrailers_works(client, variants, max_works, seen_codes)
                for w in jt_works:
                    if len(saved_records) >= max_candidates:
                        break
                    ck = _code_key(w["code"])
                    if ck in seen_codes:
                        continue
                    seen_codes.add(ck)
                    collected_works.append(w)
                    _ingest_work(w)

            if len(saved_records) < min_candidates:
                for route in route_plan:
                    if len(saved_records) >= min_candidates:
                        break
                    used_routes.add(route)
                    for w in _fetch_from_route(route, max_works):
                        if len(saved_records) >= max_candidates:
                            break
                        ck = _code_key(w["code"])
                        if ck in seen_codes:
                            continue
                        seen_codes.add(ck)
                        collected_works.append(w)
                        _ingest_work(w)

            if len(saved_records) < min_candidates:
                extra_wiki = fetch_jawiki_fanza_works(client, variants, max_works, seen_codes)
                for w in extra_wiki:
                    if len(saved_records) >= max_candidates:
                        break
                    ck = _code_key(w["code"])
                    if ck in seen_codes:
                        continue
                    seen_codes.add(ck)
                    collected_works.append(w)
                    _ingest_work(w)
        else:
            primary_routes = route_plan[:7]
            for route in primary_routes:
                if len(collected_works) >= max_works:
                    break
                used_routes.add(route)
                need = max_works - len(collected_works)
                for w in _fetch_from_route(route, need):
                    ck = _code_key(w["code"])
                    if ck not in seen_codes:
                        seen_codes.add(ck)
                        collected_works.append(w)

            if len(collected_works) < max(2, max_works // 2):
                jt_works = fetch_javtrailers_works(client, variants, max_works - len(collected_works), seen_codes)
                for w in jt_works:
                    ck = _code_key(w["code"])
                    if ck not in seen_codes:
                        seen_codes.add(ck)
                        collected_works.append(w)

            if len(collected_works) < max(2, max_works // 2):
                wiki_works = fetch_jawiki_fanza_works(client, variants, max_works - len(collected_works), seen_codes)
                for w in wiki_works:
                    ck = _code_key(w["code"])
                    if ck not in seen_codes:
                        seen_codes.add(ck)
                        collected_works.append(w)

            if len(collected_works) < max(2, max_works // 2):
                fallback = fetch_avwiki_fanza_works(client, variants, max_works - len(collected_works), seen_codes)
                for w in fallback:
                    ck = _code_key(w["code"])
                    if ck not in seen_codes:
                        seen_codes.add(ck)
                        collected_works.append(w)

            for w in collected_works:
                if len(saved_records) >= max_candidates:
                    break
                _ingest_work(w)

            # 若候选人脸仍不足 min_candidates，继续扫描尚未尝试的路线（如跨厂牌换社时期）与兜底站点
            if len(saved_records) < min_candidates:
                for route in route_plan:
                    if len(saved_records) >= min_candidates:
                        break
                    if route in used_routes:
                        continue
                    used_routes.add(route)
                    for w in _fetch_from_route(route, max_works):
                        if len(saved_records) >= max_candidates:
                            break
                        ck = _code_key(w["code"])
                        if ck in seen_codes:
                            continue
                        seen_codes.add(ck)
                        collected_works.append(w)
                        _ingest_work(w)

            if len(saved_records) < min_candidates:
                extra_jt = fetch_javtrailers_works(client, variants, max_works, seen_codes)
                for w in extra_jt:
                    if len(saved_records) >= max_candidates:
                        break
                    ck = _code_key(w["code"])
                    if ck in seen_codes:
                        continue
                    seen_codes.add(ck)
                    collected_works.append(w)
                    _ingest_work(w)

            if len(saved_records) < min_candidates:
                extra_wiki = fetch_jawiki_fanza_works(client, variants, max_works, seen_codes)
                for w in extra_wiki:
                    if len(saved_records) >= max_candidates:
                        break
                    ck = _code_key(w["code"])
                    if ck in seen_codes:
                        continue
                    seen_codes.add(ck)
                    collected_works.append(w)
                    _ingest_work(w)

            if len(saved_records) < min_candidates:
                extra_works = fetch_avwiki_fanza_works(client, variants, max_works, seen_codes)
                for w in extra_works:
                    if len(saved_records) >= max_candidates:
                        break
                    ck = _code_key(w["code"])
                    if ck in seen_codes:
                        continue
                    seen_codes.add(ck)
                    collected_works.append(w)
                    _ingest_work(w)

    added_new = len(saved_records) - initial_count
    if len(saved_records) == 0 and added_new == 0 and getattr(_NET_STATE, "ok", 0) == 0 and getattr(_NET_STATE, "err", 0) > 0:
        raise RuntimeError(f"网络断连保护：本老师 0 次 HTTP 响应 ({_NET_STATE.err} 次连接失败)，跳过落盘 done.json")

    meta_path = teacher_dir / "metadata.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for rec in saved_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    emb_arr = (
        np.stack(saved_embeddings, axis=0).astype(np.float32)
        if saved_embeddings
        else np.zeros((0, 512), dtype=np.float32)
    )
    np.save(teacher_dir / "embeddings.npy", emb_arr)

    merged_codes = list(dict.fromkeys((prev_work_codes if topup else []) + [w["code"] for w in collected_works]))
    sites_used = sorted(set((prev_sites_used if topup else []) + [w["site"] for w in collected_works]))
    info = {
        "teacher": folder,
        "finished_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "works_count": len(merged_codes),
        "work_codes": merged_codes,
        "sites_used": sites_used,
        "num_candidates": len(saved_records),
        "gallery_faces": sum(1 for r in saved_records if r["source_type"] == "gallery"),
        "preview_mp4_faces": sum(1 for r in saved_records if r["source_type"] == "preview_mp4"),
    }
    done_file.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    tag = "补捞完成" if topup else "采集完成"
    delta_str = f" (+{added_new})" if topup else ""
    print(
        f"[{tag}] {folder} | 站点={','.join(sites_used) or 'none'} | "
        f"作品={len(merged_codes)} 部 ({','.join(merged_codes[:4])}...) | "
        f"候选={len(saved_records)}{delta_str} 张 (剧照={info['gallery_faces']}, 预览片={info['preview_mp4_faces']})"
    )
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 纯在线多源官方预览片/剧照采集与人脸对齐")
    parser.add_argument(
        "--teachers",
        type=str,
        default=",".join(DEFAULT_PILOT_IDS),
        help="指定要采集的老师 ID（逗号分隔，如 065,035,016,093,067）；传 all 则跑全量 556 位",
    )
    parser.add_argument("--max-works", type=int, default=8, help="每位老师最多采样的跨年代作品数")
    parser.add_argument("--max-mp4s", type=int, default=5, help="每位老师最多下载抽帧的预览 MP4 数量，优先保证剧照覆盖并控制耗时")
    parser.add_argument("--frames-per-video", type=int, default=22, help="每部预览 MP4 均匀稀疏抽取的帧数")
    parser.add_argument("--max-candidates", type=int, default=110, help="每位老师保留的候选人脸上限")
    parser.add_argument("--min-candidates", type=int, default=60, help="触发跨厂牌/av-wiki+FANZA 补抓的候选人脸阈值")
    parser.add_argument("--workers", type=int, default=3, help="并发采集的老师线程数（GPU 推理内部加锁串行）")
    parser.add_argument("--force", action="store_true", help="忽略 done.json 强制重采")
    parser.add_argument("--topup", action="store_true", help="增量补捞模式：保留现有候选人脸，优先补足至 min_candidates")
    parser.add_argument(
        "--source-mode",
        type=str,
        choices=["official", "swx", "hybrid"],
        default="official",
        help="采源轨道：official（V1 官方）、swx（仅 manko.fun/SWX 剧照）、hybrid（SWX 剧照 + V1 官方预览双轨）",
    )
    parser.add_argument("--enable-swx", action="store_true", help="快捷开关：若未显式指定 source-mode，则启用 hybrid 双轨")
    parser.add_argument("--swx-max-works", type=int, default=24, help="SWX 轨道每位老师跨年代抽样作品上限")
    parser.add_argument("--plan-json", type=str, default="", help="可选分层采源计划 JSON，按老师 ID 覆盖 max_works/max_mp4s/max_candidates")
    parser.add_argument("--roster-csv", type=str, default="", help="覆盖默认 data/roster.csv（可用于新增正类或负类名单）")
    parser.add_argument("--output-root", type=str, default="", help="覆盖默认候选输出目录（如 data/raw_faces_distractors_candidates）")
    args = parser.parse_args()

    source_mode = args.source_mode
    if args.enable_swx and source_mode == "official":
        source_mode = "hybrid"

    cfg = load_project_config()
    out_root = (
        Path(args.output_root)
        if args.output_root
        else WORKSPACE / cfg["paths"].get("raw_faces_candidates_dir", "data/raw_faces_candidates")
    )
    clean_root = WORKSPACE / cfg["paths"]["raw_faces_clean_dir"]
    val_root = WORKSPACE / cfg["paths"]["val_hell_test_dir"]
    out_root.mkdir(parents=True, exist_ok=True)

    plan_overrides: dict[str, dict[str, Any]] = {}
    if args.plan_json:
        p_path = Path(args.plan_json)
        if p_path.exists():
            plan_overrides = json.loads(p_path.read_text(encoding="utf-8"))

    roster_rows = load_roster(Path(args.roster_csv)) if args.roster_csv else load_roster()
    spec = args.teachers.strip()
    if spec.lower() == "all":
        selected_rows = roster_rows
    elif spec.lower() == "clean_lt30":
        cs_path = clean_root / "clean_summary.json"
        if not cs_path.exists():
            print(f"未找到清洗摘要: {cs_path}，请先运行 02_cluster_clean.py。")
            return 1
        cs_data = json.loads(cs_path.read_text(encoding="utf-8"))
        wanted = {item["teacher"].split("_", 1)[0] for item in cs_data if int(item.get("final_count", 0)) < 30}
        selected_rows = [r for r in roster_rows if r["id"].strip().zfill(3) in wanted]
    elif spec.lower() == "low":
        selected_rows = []
        for r in roster_rows:
            df = out_root / r["folder"] / "done.json"
            if not df.exists():
                selected_rows.append(r)
            else:
                try:
                    info = json.loads(df.read_text(encoding="utf-8"))
                    if int(info.get("num_candidates", 0)) < 30:
                        selected_rows.append(r)
                except Exception:
                    selected_rows.append(r)
    else:
        wanted: set[str] = set()
        for token in spec.split(","):
            token = token.strip()
            if not token:
                continue
            m_rng = re.match(r"^(\d+)-(\d+)$", token)
            if m_rng:
                lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
                for n in range(lo, hi + 1):
                    wanted.add(f"{n:03d}")
            elif token.isdigit():
                wanted.add(token.zfill(3))
            else:
                wanted.add(token)
        selected_rows = [
            r for r in roster_rows if r["id"].strip().zfill(3) in wanted or r["name_jp"] in wanted or r["folder"] in wanted
        ]

    if not selected_rows:
        print("未匹配到任何老师，请检查 --teachers 参数。")
        return 1

    val_sha_set, val_dhashes = load_val_guard(val_root)
    print(f"已加载考卷防泄露守卫: {len(val_sha_set)} 条 SHA-256 / {len(val_dhashes)} 条 dHash")
    print(
        f"初始化 InsightFace (CUDA) 并准备采集 {len(selected_rows)} 位老师 "
        f"(mode={source_mode}, workers={args.workers}, swx_max_works={args.swx_max_works}, max_mp4s={args.max_mp4s})..."
    )

    face_app = load_face_app(det_size=(640, 640))

    swx_client: SwxClient | None = None
    if source_mode in ("swx", "hybrid"):
        swx_client = SwxClient()
        swx_host = swx_client.connect()
        print(f"SWX 适配器就绪，当前 API 节点: {swx_host}")

    faleno_index: dict[str, list[tuple[str, str]]] = {}
    if source_mode != "swx":
        with httpx.Client(timeout=15.0, follow_redirects=True, headers=HEADERS) as client:
            faleno_index = build_faleno_index(client)
            print(f"已预加载 FALENO/DAHLIA 女优索引: {len(faleno_index)} 位")

    summary: list[dict[str, Any]] = []
    failed_log_path = out_root / "failed_teachers.jsonl"
    failed_lock = threading.Lock()
    total_count = len(selected_rows)
    done_count = 0

    def _record_failure(folder_name: str, exc: Exception) -> None:
        msg = f"{type(exc).__name__}: {exc}"
        print(f"[采集异常] {folder_name}: {msg}")
        entry = {
            "teacher": folder_name,
            "error": msg,
            "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        }
        with failed_lock:
            with failed_log_path.open("a", encoding="utf-8") as ff:
                ff.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _row_kwargs(row: dict[str, str]) -> dict[str, Any]:
        ov = plan_overrides.get(row["id"].strip().zfill(3)) or plan_overrides.get(row["folder"]) or {}
        return {
            "row": row,
            "faleno_index": faleno_index,
            "face_app": face_app,
            "out_root": out_root,
            "val_sha_set": val_sha_set,
            "val_dhashes": val_dhashes,
            "max_works": int(ov.get("max_works", args.max_works)),
            "max_mp4s": int(ov.get("max_mp4s", args.max_mp4s)),
            "frames_per_video": int(ov.get("frames_per_video", args.frames_per_video)),
            "max_candidates": int(ov.get("max_candidates", args.max_candidates)),
            "min_candidates": int(ov.get("min_candidates", args.min_candidates)),
            "force": args.force,
            "topup": args.topup,
            "source_mode": source_mode,
            "swx_client": swx_client,
            "swx_max_works": int(ov.get("swx_max_works", args.swx_max_works)),
        }

    if args.workers <= 1 or total_count <= 1:
        for row in selected_rows:
            folder_name = row["folder"]
            try:
                res = process_teacher(**_row_kwargs(row))
                summary.append(res)
            except Exception as exc:
                _record_failure(folder_name, exc)
            done_count += 1
            print(f"[进度 {done_count}/{total_count}]")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(process_teacher, **_row_kwargs(row)): row["folder"]
                for row in selected_rows
            }
            for fut in as_completed(futs):
                folder_name = futs[fut]
                try:
                    summary.append(fut.result())
                except Exception as exc:
                    _record_failure(folder_name, exc)
                done_count += 1
                print(f"[进度 {done_count}/{total_count}]")

    total_faces = sum(s.get("num_candidates", 0) for s in summary)
    print("=" * 64)
    print(f"Phase 2 采集汇总: {len(summary)} 位老师，共捕获候选人脸 {total_faces} 张 -> {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
