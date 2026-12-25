"""manko.fun (SWX) JSON/Base91 目录与 800px 剧照适配器。

核心规范：
1. 动态从 https://manko.fun/ 读取 window.ip / window.ip2（回退 klan6.shop / chinaevergreeen.com）；
2. 仅请求 JSON 元数据与 backdrop_images 静态剧照（image.healertanker.com），严禁请求 HLS CDN；
3. 遇到 403 / 503 / Cloudflare 挑战立即记日志并跳过，绝不绕过；
4. 内置主机级信号量、礼貌随机延时与有限重试，支持跨年代均匀交错抽样及演员发现。
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np

HOME_URL = "https://manko.fun/"
DEFAULT_API_HOSTS = ("klan6.shop", "chinaevergreeen.com")
BLOCKED_HLS_HOSTS = ("jmv1.grayson-store.site", "c.surrit.com")

B91_ALPHABET = (
    'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
    '!#$%&()*+,./:;<=>?@[]^_`{|}~"'
)
_B91_TABLE = {c: i for i, c in enumerate(B91_ALPHABET)}

SWX_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://manko.fun/",
    "Origin": "https://manko.fun",
    "Accept-Language": "ja,zh-CN;q=0.9,en;q=0.8",
}

CODE_RE = re.compile(r"\b([A-Z]{2,8})[-_ ]?(\d{2,7})\b", re.I)
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
COMPILATION_CODE_RE = re.compile(
    r"^(?:OFJE|MIZD|JUSD|IDBD|KABD|PBD|MKCK|MKCD|CJOB|SIVR|IPVR|KAVR|MDVR|CAWDVR|PRVR|MIVR|RDVR|VR)",
    re.I,
)
COMPILATION_TITLE_RE = re.compile(
    r"(?:BEST|ベスト|総集編|4時間|8時間|12時間|16時間|コンプリート|Memorial|\bVR\b)",
    re.I,
)

_HOST_SEMS_LOCK = threading.Lock()
_HOST_SEMS: dict[str, threading.Semaphore] = {}


def _get_host_sem(host: str, limit: int = 4) -> threading.Semaphore:
    with _HOST_SEMS_LOCK:
        sem = _HOST_SEMS.get(host)
        if sem is None:
            sem = threading.Semaphore(limit)
            _HOST_SEMS[host] = sem
        return sem


def b91_decode(value: str) -> bytes:
    """解码 SWX 接口返回的 Base91 字符串。"""
    result = bytearray()
    queue = 0
    bits = 0
    pending = -1
    for char in value:
        symbol = _B91_TABLE.get(char)
        if symbol is None:
            continue
        if pending < 0:
            pending = symbol
            continue
        pending += symbol * 91
        queue |= pending << bits
        bits += 13 if (pending & 8191) > 88 else 14
        while bits >= 8:
            result.append(queue & 255)
            queue >>= 8
            bits -= 8
        pending = -1
    if pending >= 0:
        result.append((queue | (pending << bits)) & 255)
    return bytes(result)


def normalize_name_key(value: str) -> str:
    return re.sub(r"[\s\u3000・･\-（）()]+", "", unicodedata.normalize("NFKC", value or "")).casefold()


def _iter_name_strings(value: Any):
    if isinstance(value, str):
        for part in re.split(r"[、,/／;；|]+", value):
            part = part.strip()
            if part:
                yield part
    elif isinstance(value, dict):
        for v in value.values():
            yield from _iter_name_strings(v)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_name_strings(item)


def normalize_work_code(value: str) -> str | None:
    if not value:
        return None
    m = CODE_RE.search(value.strip().upper())
    if not m:
        return None
    prefix, num = m.group(1), m.group(2)
    return f"{prefix}-{int(num):03d}" if len(num) <= 3 else f"{prefix}-{num}"


def is_safe_still_url(url: str) -> bool:
    try:
        p = urlsplit(url)
        host = (p.hostname or "").lower()
        if p.scheme not in ("http", "https") or not host:
            return False
        if any(bh in host for bh in BLOCKED_HLS_HOSTS):
            return False
        if p.path.lower().endswith((".m3u8", ".ts", ".mp4")):
            return False
        return bool(re.search(r"\.(?:jpg|jpeg|png|webp)$", p.path, re.I))
    except Exception:
        return False


def spread_order(items: list[Any], limit: int) -> list[Any]:
    """跨年代首尾中均匀交错抽样。"""
    n = len(items)
    if n <= 1 or limit <= 0:
        return list(items[: max(0, limit)])
    k = min(n, limit)
    idxs = [int(i) for i in np.linspace(0, n - 1, num=k, dtype=int)]
    uniq = list(dict.fromkeys(idxs))
    out: list[Any] = []
    left, right = 0, len(uniq) - 1
    while left <= right:
        out.append(items[uniq[left]])
        if left != right:
            out.append(items[uniq[right]])
        left += 1
        right -= 1
    return out


@dataclass(frozen=True)
class SwxActor:
    person_id: str
    name: str
    aliases: tuple[str, ...] = ()
    profile_path: str = ""


@dataclass(frozen=True)
class SwxWork:
    work_id: str
    code: str
    date: str = ""
    maker: str = ""
    title: str = ""


class SwxClient:
    """线程安全的 SWX JSON/剧照客户端，自动发现主备站并在 403/503 时跳过。"""

    def __init__(
        self,
        timeout: float = 15.0,
        min_delay: float = 0.08,
        max_delay: float = 0.22,
        max_retries: int = 2,
    ) -> None:
        self.timeout = timeout
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self._hosts: list[str] = list(DEFAULT_API_HOSTS)
        self._active_host: str | None = None
        self._blocked_hosts: set[str] = set()
        self._connected = False
        self.stats: dict[str, int] = {"api_ok": 0, "api_err": 0, "cf_skip": 0}

    def _polite_sleep(self) -> None:
        if self.max_delay > 0:
            time.sleep(random.uniform(self.min_delay, self.max_delay))

    def connect(self, client: httpx.Client | None = None) -> str:
        with self._lock:
            if self._connected and self._active_host and self._active_host not in self._blocked_hosts:
                return self._active_host

        own_client = client is None
        cli = client or httpx.Client(timeout=self.timeout, follow_redirects=True, headers=SWX_HEADERS)
        discovered: list[str] = []
        try:
            resp = cli.get(HOME_URL, headers=SWX_HEADERS)
            if resp.status_code == 200:
                found = re.findall(r"window\.ip2?\s*=\s*['\"]([a-z0-9.-]+)['\"]", resp.text, re.I)
                for h in found:
                    h = h.strip().lower()
                    if h and h not in discovered:
                        discovered.append(h)
        except Exception:
            pass
        finally:
            if own_client:
                cli.close()

        for fallback in DEFAULT_API_HOSTS:
            if fallback not in discovered:
                discovered.append(fallback)

        with self._lock:
            self._hosts = discovered
            usable = [h for h in self._hosts if h not in self._blocked_hosts]
            self._active_host = usable[0] if usable else self._hosts[0]
            self._connected = True
            return self._active_host

    def _pick_host(self) -> str | None:
        if not self._connected:
            self.connect()
        with self._lock:
            if self._active_host and self._active_host not in self._blocked_hosts:
                return self._active_host
            for h in self._hosts:
                if h not in self._blocked_hosts:
                    self._active_host = h
                    return h
            return None

    def _mark_blocked(self, host: str, reason: str) -> None:
        with self._lock:
            if host not in self._blocked_hosts:
                self._blocked_hosts.add(host)
                self.stats["cf_skip"] += 1
                print(f"[SWX-跳过] 主机 {host} 触发访问限制 ({reason})，已切换/跳过，绝不绕过。")
            if self._active_host == host:
                self._active_host = None

    def _get_json(
        self,
        route: str,
        params: dict[str, Any] | None = None,
        client: httpx.Client | None = None,
    ) -> tuple[dict[str, Any], Any] | None:
        own_client = client is None
        cli = client or httpx.Client(timeout=self.timeout, follow_redirects=True, headers=SWX_HEADERS)
        try:
            for _host_try in range(len(self._hosts) + 1):
                host = self._pick_host()
                if not host:
                    return None
                url = f"https://{host}{route}"
                sem = _get_host_sem(host, limit=4)
                for attempt in range(self.max_retries + 1):
                    self._polite_sleep()
                    try:
                        with sem:
                            resp = cli.get(url, params=params, headers=SWX_HEADERS)
                        if resp.status_code in (403, 503, 429) or resp.headers.get("cf-mitigated"):
                            self._mark_blocked(host, f"HTTP {resp.status_code}")
                            break
                        if resp.status_code != 200:
                            if attempt < self.max_retries and resp.status_code >= 500:
                                time.sleep(0.5 * (2**attempt))
                                continue
                            with self._lock:
                                self.stats["api_err"] += 1
                            return None
                        outer = resp.json()
                        raw_data = outer.get("data")
                        if isinstance(raw_data, str):
                            decoded = json.loads(b91_decode(raw_data).decode("utf-8", errors="replace"))
                        else:
                            decoded = raw_data
                        with self._lock:
                            self.stats["api_ok"] += 1
                        return outer, decoded
                    except Exception:
                        if attempt < self.max_retries:
                            time.sleep(0.8 * (2**attempt))
                            continue
                        with self._lock:
                            self.stats["api_err"] += 1
                        # 瞬时网络抖动不永久拉黑主机，避免单次断连导致后续全量空跑
                        time.sleep(1.5)
                        break
            return None
        finally:
            if own_client:
                cli.close()

    def search_actor(
        self,
        name_jp: str,
        aliases: list[str] | None = None,
        client: httpx.Client | None = None,
    ) -> SwxActor | None:
        """按日文名与别名查找 SWX 演员，优先精确匹配。"""
        terms = [t.strip() for t in dict.fromkeys([name_jp, *(aliases or [])]) if t and t.strip()]
        if not terms:
            return None
        expected_keys = {normalize_name_key(t) for t in terms}

        for term in terms:
            res = self._get_json("/swx/searchBy", {"keyword": term, "by": "actress", "page": 1}, client=client)
            if not res:
                continue
            _, items = res
            if not isinstance(items, list) or not items:
                continue

            exact_primary: list[SwxActor] = []
            exact_any: list[SwxActor] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                pid = str(item.get("person_id") or "").strip()
                if not SAFE_ID_RE.match(pid):
                    continue
                actor_name = str(item.get("name") or "").strip()
                aka_list = tuple(dict.fromkeys(_iter_name_strings(item.get("also_known_as"))))
                actor_obj = SwxActor(
                    person_id=pid,
                    name=actor_name,
                    aliases=aka_list,
                    profile_path=str(item.get("profile_path") or ""),
                )
                primary_key = normalize_name_key(actor_name)
                all_keys = {primary_key} | {normalize_name_key(a) for a in aka_list}
                if primary_key in expected_keys:
                    exact_primary.append(actor_obj)
                elif expected_keys & all_keys:
                    exact_any.append(actor_obj)

            candidates = exact_primary or exact_any
            if len(candidates) == 1:
                return candidates[0]
            if len(candidates) > 1:
                # 若存在多条同名条目，选作品总数最多的那个（通常是主档案）
                best_actor = candidates[0]
                best_total = -1
                for cand in candidates[:4]:
                    wres = self._get_json(
                        "/swx/movie/search",
                        {"person_id": cand.person_id, "page": 1, "size": 5},
                        client=client,
                    )
                    total = int((wres[0].get("total") or 0)) if wres else 0
                    if total > best_total:
                        best_total = total
                        best_actor = cand
                return best_actor
        return None

    def list_actor_works(
        self,
        person_id: str,
        max_pages: int = 8,
        size: int = 50,
        client: httpx.Client | None = None,
    ) -> list[SwxWork]:
        """分页拉取演员非合集/非VR 作品，按发行日期升序排列。"""
        if not SAFE_ID_RE.match(str(person_id)):
            return []
        works: dict[str, SwxWork] = {}
        seen_raw = 0
        for page in range(1, max_pages + 1):
            res = self._get_json(
                "/swx/movie/search",
                {"person_id": str(person_id), "page": page, "size": size},
                client=client,
            )
            if not res:
                break
            outer, items = res
            if not isinstance(items, list) or not items:
                break
            seen_raw += len(items)
            for item in items:
                if not isinstance(item, dict):
                    continue
                wid = str(item.get("_id") or "").strip()
                raw_title = str(item.get("title") or "").strip()
                display_title = str(item.get("title_display_name") or raw_title).strip()
                tags = str(item.get("tags") or "")
                code = normalize_work_code(raw_title) or normalize_work_code(display_title)
                if not code or not SAFE_ID_RE.match(wid):
                    continue
                if COMPILATION_CODE_RE.search(code) or COMPILATION_TITLE_RE.search(f"{display_title} {tags}"):
                    continue
                date_str = str(item.get("share_date") or item.get("startyear") or "").strip()
                if not re.match(r"^(19|20)\d{2}", date_str):
                    date_str = ""
                maker = str(item.get("maker") or "").strip()
                works.setdefault(code, SwxWork(work_id=wid, code=code, date=date_str, maker=maker, title=display_title))
            total = int(outer.get("total") or 0)
            if total > 0 and seen_raw >= total:
                break
        return sorted(works.values(), key=lambda w: (w.date or "9999", w.code))

    def fetch_work_backdrops(
        self,
        work_id: str,
        include_cover_fallback: bool = False,
        client: httpx.Client | None = None,
    ) -> list[str]:
        """获取单部作品的 800px 剧照列表（绝不触碰 HLS 字段）。"""
        if not SAFE_ID_RE.match(str(work_id)):
            return []
        res = self._get_json(f"/swx/movie/detail/{work_id}", client=client)
        if not res:
            return []
        _, item = res
        if not isinstance(item, dict):
            return []
        urls: list[str] = []
        backdrops = item.get("backdrop_images") or []
        if isinstance(backdrops, list):
            for u in backdrops:
                if isinstance(u, str) and is_safe_still_url(u) and u not in urls:
                    urls.append(u)
        if not urls and include_cover_fallback:
            for key in ("cover_image", "wide_thumbnail"):
                u = item.get(key)
                if isinstance(u, str) and is_safe_still_url(u) and u not in urls:
                    urls.append(u)
        return urls

    def fetch_works_for_pipeline(
        self,
        name_variants: list[str],
        limit: int = 24,
        seen_codes: set[str] | None = None,
        max_pages: int = 8,
        client: httpx.Client | None = None,
    ) -> list[dict[str, Any]]:
        """为 01_fetch_and_crop.py 提供跨年代均匀抽样的 SWX 剧照作品列表。"""
        if not name_variants or limit <= 0:
            return []
        actor = self.search_actor(name_variants[0], name_variants[1:], client=client)
        if actor is None:
            return []
        all_works = self.list_actor_works(actor.person_id, max_pages=max_pages, client=client)
        if not all_works:
            return []

        seen_norm = seen_codes or set()

        def _ck(code: str) -> str:
            return re.sub(r"[^A-Z0-9]", "", code.upper())

        fresh_works = [w for w in all_works if _ck(w.code) not in seen_norm]
        picked = spread_order(fresh_works, limit=limit)
        out: list[dict[str, Any]] = []
        for w in picked:
            gallery_urls = self.fetch_work_backdrops(w.work_id, client=client)
            if not gallery_urls:
                continue
            out.append(
                {
                    "code": w.code,
                    "site": "SWX",
                    "image_urls": gallery_urls,
                    "mp4_urls": [],
                    "date": w.date,
                    "maker": w.maker,
                }
            )
        return out

    def search_movies_page(
        self,
        keyword: str = "",
        page: int = 1,
        size: int = 50,
        client: httpx.Client | None = None,
    ) -> tuple[int, list[dict[str, Any]]]:
        """按关键词/厂牌前缀分页拉取作品列表（用于发现热门正类或负类演员）。"""
        params: dict[str, Any] = {"page": page, "size": size}
        if keyword:
            params["keyword"] = keyword
        res = self._get_json("/swx/movie/search", params=params, client=client)
        if not res:
            return 0, []
        outer, items = res
        total = int(outer.get("total") or 0)
        return total, items if isinstance(items, list) else []

    def search_actresses_page(
        self,
        keyword: str = "",
        page: int = 1,
        client: httpx.Client | None = None,
    ) -> tuple[int, list[dict[str, Any]]]:
        """分页检索演员目录。"""
        params: dict[str, Any] = {"by": "actress", "page": page}
        if keyword:
            params["keyword"] = keyword
        res = self._get_json("/swx/searchBy", params=params, client=client)
        if not res:
            return 0, []
        outer, items = res
        total = int(outer.get("total") or 0)
        return total, items if isinstance(items, list) else []
