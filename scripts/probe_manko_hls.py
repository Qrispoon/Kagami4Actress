#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""manko.fun 公开接口与 HLS 最小验证探针。

安全边界：
- 仅做极低频最小探测：首页/最多 3 个同源 JS、1 次检索、1 个详情/播放信息、
  1 个 m3u8（若为 Master Playlist，则再读取 1 个选中清晰度的媒体列表，视为同一 HLS 链路）、
  最多 1 个抽样分片（fMP4 时额外读取 1 个初始化 map，不下载整部视频）。
  若详情页未直出 m3u8，默认不追加第二次播放信息请求；确需二次 API 时显式传 --allow-player-api。
- 遇到 403/503/Cloudflare 挑战/Turnstile/CAPTCHA/登录墙/付费墙/DRM 或
  非 NONE 的 #EXT-X-KEY 时立刻停止并返回非 0 退出码。
- 分片只落在系统临时目录，解码完成后在 finally 中立即删除；不保存任何帧或截图。
- 所有输出只包含脱敏后的接口 URL、字段结构、类型占位、字节头特征与解码指标，
  不打印视频标题、封面、完整页面 dump 或任何凭据。

示例：
  .venv\\python.exe scripts/probe_manko_hls.py --query SSIS-001 --page 1 --check-face
  .venv\\python.exe scripts/probe_manko_hls.py --query SSIS-001 --no-probe-hls
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit, urlunsplit

# 运行期不写 .pyc，避免在 scripts/__pycache__ 留下额外文件。
sys.dont_write_bytecode = True

try:
    import httpx
except Exception as exc:  # pragma: no cover - 启动环境缺依赖时给出明确原因
    print(f"[FATAL] 缺少 httpx：{exc}", file=sys.stderr)
    raise SystemExit(3)

try:
    import cv2
    import numpy as np
except Exception as exc:  # pragma: no cover
    print(f"[FATAL] 缺少 numpy/cv2：{exc}", file=sys.stderr)
    raise SystemExit(3)

DEFAULT_BASE = "https://manko.fun"
DEFAULT_QUERY = "SSIS-001"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
POLITE_DELAY_S = 0.35
MAX_TEXT_CHARS = 2_500_000
MAX_JS_FILES = 3
MAX_SEGMENT_BYTES_DEFAULT_MB = 32
MAX_MAP_BYTES = 8 * 1024 * 1024
MAX_DECODE_FRAMES = 600

BLOCK_HTTP_STATUS = {401, 402, 403, 407, 429, 503}
CHALLENGE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "cloudflare_challenge",
        re.compile(
            r"just a moment|checking your browser|cf-challenge|__cf_chl|"
            r"attention required|error code: 10(?:0[0-9]|2[0-9])|"
            r"verify you are human|checking if the site connection is secure",
            re.I,
        ),
    ),
    (
        "turnstile",
        re.compile(
            r"cf-turnstile|challenges\.cloudflare\.com/turnstile|turnstile\.render",
            re.I,
        ),
    ),
    (
        "captcha",
        re.compile(
            r"g-recaptcha|h-captcha|recaptcha/api|geetest|captcha|"
            r"人机验证|安全验证|滑动验证|验证码",
            re.I,
        ),
    ),
]
LOGIN_PATTERNS = re.compile(
    r"login required|sign in to continue|must be logged in|"
    r"please log in to (?:view|watch|continue)|login to (?:view|watch|continue)|"
    r"sign in to (?:view|watch|continue)|subscription required|"
    r"ログインが必要|ログインしてください|ログインして|请先登录|登录后查看|登录后继续|登录后观看|"
    r"有料会員限定|付费观看|付费内容|会员专享|メンバー限定",
    re.I,
)
PAYWALL_PATTERNS = re.compile(
    r"paywall|premium only|subscribe to (?:continue|view|watch)|购买后观看|开通会员",
    re.I,
)
DRM_STRONG_PATTERNS = re.compile(
    r"widevine|fairplay|playready|license[_-]?url|drm[_-]?key|skd://",
    re.I,
)
STATIC_EXT_RE = re.compile(
    r"\.(?:js|mjs|css|map|png|jpe?g|gif|webp|svg|ico|woff2?|ttf|eot|mp4|webm|"
    r"mp3|aac|pdf|zip|rar|txt|xml)(?:$|[?#])",
    re.I,
)


# ---------------------------------------------------------------------------
# 异常与基础工具
# ---------------------------------------------------------------------------


class ProbeBlocked(RuntimeError):
    """被门禁/挑战/加密/DRM 拦住，必须立即停止。"""

    def __init__(self, reason: str, *, status: int | None = None, evidence: str = ""):
        self.reason = reason
        self.status = status
        self.evidence = evidence
        super().__init__(reason)


class EncryptedHls(ProbeBlocked):
    """HLS 加密（#EXT-X-KEY 或 #EXT-X-SESSION-KEY 非 NONE）。"""


class ProbeFailure(RuntimeError):
    """网络、解析或解码失败，但不是绕过型门禁。"""


@dataclass
class RequestRecord:
    step: str
    method: str
    url: str
    status: int
    ctype: str
    size: int
    ms: int
    hops: int = 0


@dataclass
class RequestLog:
    records: list[RequestRecord] = field(default_factory=list)

    def add(
        self,
        step: str,
        method: str,
        url: str,
        status: int,
        ctype: str,
        size: int,
        elapsed_s: float,
        hops: int = 0,
    ) -> None:
        self.records.append(
            RequestRecord(
                step=step,
                method=method,
                url=sanitize_url(url),
                status=status,
                ctype=(ctype or "").split(";")[0].strip().lower(),
                size=size,
                ms=int(round(elapsed_s * 1000)),
                hops=int(hops),
            )
        )

    def print_all(self) -> None:
        print(f"[requests] logical={len(self.records)} actual={len(self.records) + sum(r.hops for r in self.records)}")
        for i, r in enumerate(self.records, 1):
            print(
                f"  #{i} {r.step} {r.method} {r.url} -> {r.status} "
                f"{r.ctype or '-'} {r.size}B {r.ms}ms redirects={r.hops}"
            )


STATIC_PATH_WORDS = {
    "api",
    "ajax",
    "v1",
    "v2",
    "v3",
    "search",
    "find",
    "lookup",
    "filter",
    "keyword",
    "query",
    "actress",
    "actor",
    "actors",
    "actresses",
    "video",
    "videos",
    "play",
    "watch",
    "vod",
    "detail",
    "movie",
    "av",
    "v",
    "list",
    "items",
    "item",
    "info",
    "source",
    "sources",
    "hls",
    "m3u8",
    "stream",
    "data",
    "page",
    "pages",
    "new",
    "hot",
    "latest",
    "random",
    "login",
    "register",
    "user",
    "auth",
    "config",
    "public",
    "index",
    "main",
    "app",
    "assets",
    "js",
    "css",
    "poster",
    "cover",
    "image",
    "images",
    "img",
    "thumb",
    "thumbs",
    "tag",
    "tags",
    "category",
    "categories",
    "maker",
    "label",
    "series",
    "favicon",
    "robots",
    "sitemap",
}
PLAY_ROUTE_WORDS = {"video", "videos", "play", "watch", "vod", "detail", "movie", "av", "v"}
SEARCH_ROUTE_WORDS = {"search", "find", "lookup", "filter", "keyword", "query", "actress", "actor"}
STATIC_FILE_RE = re.compile(
    r"\.(?:js|mjs|css|map|png|jpe?g|gif|webp|svg|ico|woff2?|ttf|eot|mp4|webm|mp3|aac|pdf)$",
    re.I,
)


def mask_path_for_output(path: str) -> str:
    """对展示用 URL 路径做统一脱敏：保留接口结构词，遮蔽 ID/标题 slug/令牌。"""
    parts = (path or "/").split("/")
    route_mode = ""
    for i, seg in enumerate(parts):
        if not seg:
            continue
        low = seg.lower()
        if low in PLAY_ROUTE_WORDS:
            route_mode = "play"
            continue
        if low in SEARCH_ROUTE_WORDS:
            route_mode = "search"
            continue
        if seg.startswith("{") and seg.endswith("}"):
            continue
        if low in STATIC_PATH_WORDS:
            route_mode = ""
            continue
        if re.fullmatch(r"v\d+", low):
            continue
        if route_mode == "play":
            parts[i] = "{id}"
            continue
        if route_mode == "search":
            parts[i] = "{query}"
            route_mode = ""
            continue
        if STATIC_FILE_RE.search(seg):
            continue
        if re.fullmatch(r"[0-9a-fA-F]{8}-[0-9a-fA-F-]{16,}", seg):
            parts[i] = "{id}"
        elif re.fullmatch(r"[0-9a-fA-F]{12,}", seg):
            parts[i] = "{id}"
        elif re.fullmatch(r"\d{3,}", seg):
            parts[i] = "{id}"
        elif re.search(r"[A-Za-z]{2,6}[-_]\d{2,5}", seg):
            parts[i] = "{code}"
        elif "%" in seg or any(ord(c) > 127 for c in seg):
            parts[i] = "{token}"
        elif len(seg) >= 12 and re.search(r"\d", seg) and re.search(r"[A-Za-z]", seg):
            parts[i] = "{id}"
        elif not STATIC_FILE_RE.search(seg) and len(seg) > 24:
            parts[i] = "{token}"
    return "/".join(parts)


def safe_field_key(key: Any) -> str:
    s = str(key)
    if not s:
        return "{empty_key}"
    if len(s) > 48 or re.search(r"[\s。！？!?,;；/\\\"'<>]", s):
        return f"{{key:len={len(s)}}}"
    if not re.match(r"^[\w.\-\[\]]+$", s, re.UNICODE):
        return f"{{key:len={len(s)}}}"
    return s


def sanitize_url(url: str) -> str:
    """保留接口路径结构与参数名，替换敏感/高熵路径段和所有参数值。"""
    try:
        p = urlsplit(url)
    except ValueError:
        return "<invalid-url>"
    host = p.hostname or ""
    try:
        port = p.port
    except ValueError:
        port = None
    if port:
        host = f"{host}:{port}"
    path = mask_path_for_output(p.path or "/")
    qnames = [k for k, _ in parse_qsl(p.query, keep_blank_values=True)]
    q = "&".join(f"{safe_field_key(k)}={{...}}" for k in qnames)
    out = f"{p.scheme}://{host}{path}" if p.scheme else f"{host}{path}"
    if q:
        out += f"?{q}"
    return out


def redact_text(text: str, limit: int = 400) -> str:
    """错误信息里也可能带完整 URL，统一脱敏并截断。"""
    if not text:
        return ""
    text = re.sub(r"https?://[^\s\"'<>]+", lambda m: sanitize_url(m.group(0)), text)
    text = re.sub(r"[A-Za-z]{2,6}[-_]\d{2,5}", "{code}", text)
    return text[:limit]


def join_url(base: str, raw: str) -> str:
    raw = (raw or "").strip().replace("\\/", "/")
    if raw.startswith("//"):
        return f"{urlsplit(base).scheme or 'https'}:{raw}"
    return urljoin(base, raw)


def merge_query(url: str, params: dict[str, Any]) -> str:
    if not params:
        return url
    parts = urlsplit(url)
    q = dict(parse_qsl(parts.query, keep_blank_values=True))
    for k, v in params.items():
        if v is not None:
            q[str(k)] = str(v)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(q), parts.fragment))


def normalize_escaped(text: str) -> str:
    return (
        text.replace("\\/", "/")
        .replace("\\u0026", "&")
        .replace("\\u003d", "=")
        .replace("\\u003f", "?")
        .replace("\\u002F", "/")
        .replace("\\u002f", "/")
        .replace("\\u003A", ":")
        .replace("\\u003a", ":")
        .replace("&amp;", "&")
    )


def html_to_text_snippet(text: str) -> str:
    return html_lib.unescape(text or "")


def sleep_polite() -> None:
    time.sleep(POLITE_DELAY_S)


# ---------------------------------------------------------------------------
# 门禁检测与 HTTP 基础层
# ---------------------------------------------------------------------------


def _challenge_label(text: str) -> str:
    for label, pat in CHALLENGE_PATTERNS:
        if pat.search(text or ""):
            return label
    return ""


def _classify_gate(text: str) -> str:
    label = _challenge_label(text)
    if label:
        return label
    if LOGIN_PATTERNS.search(text or ""):
        return "login_wall"
    if PAYWALL_PATTERNS.search(text or ""):
        return "paywall"
    if DRM_STRONG_PATTERNS.search(text or ""):
        return "drm_marker"
    return ""


def detect_block_parts(
    status: int,
    headers: Any,
    text: str,
    step: str,
    *,
    http_errors: bool = True,
) -> None:
    """统一识别 HTTP 403/503、CF 挑战、CAPTCHA、登录/付费墙与 DRM 标记。"""
    items = headers.items() if hasattr(headers, "items") else headers
    hlow = {str(k).lower(): str(v).lower() for k, v in items}
    cf_mitigated = hlow.get("cf-mitigated", "")
    if "challenge" in cf_mitigated:
        raise ProbeBlocked(
            f"{step}: cloudflare_challenge",
            status=status,
            evidence=f"cf-mitigated={cf_mitigated}",
        )

    if status in BLOCK_HTTP_STATUS:
        gate = _classify_gate(text)
        evidence = gate or f"http_{status}"
        if hlow.get("server", "").find("cloudflare") >= 0:
            evidence += ",server=cloudflare"
        if hlow.get("cf-ray"):
            evidence += ",cf-ray=present"
        raise ProbeBlocked(f"{step}: {evidence}", status=status, evidence=evidence)

    # 不论 HTTP 状态码，只要正文出现 CF/Turnstile/CAPTCHA/登录墙/付费墙/DRM 标记就停手。
    gate = _classify_gate(text)
    if gate == "drm_marker":
        raise ProbeBlocked(f"{step}: drm_marker", status=status, evidence="DRM marker in page")
    if gate:
        raise ProbeBlocked(f"{step}: {gate}", status=status, evidence=gate)

    if http_errors:
        if status >= 500:
            raise ProbeFailure(f"{step}: HTTP {status}")
        if status >= 400:
            raise ProbeFailure(f"{step}: HTTP {status}")


class Probe:
    def __init__(self, args: argparse.Namespace, client: httpx.Client, log: RequestLog):
        self.args = args
        self.client = client
        self.log = log
        self.base_url = args.base_url.rstrip("/") + "/"
        self.origin = f"{urlsplit(self.base_url).scheme}://{urlsplit(self.base_url).netloc}"
        self.site_origin = self.origin
        self.home_url = self.base_url
        self.home_html = ""
        self.js_texts: list[tuple[str, str]] = []
        self.home_anchors: list[dict[str, Any]] = []
        self.home_forms: list[dict[str, Any]] = []
        self.api_candidates: list[dict[str, Any]] = []
        self.detail_url = ""
        self.search_url = ""
        self.m3u8_url = ""
        self.selected_id = ""

    # -------------------------- HTTP --------------------------

    def _headers(self, *, referer: str | None = None, accept: str | None = None, api: bool = False) -> dict[str, str]:
        h = {
            "User-Agent": USER_AGENT,
            "Accept": accept or "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,ja;q=0.8,en;q=0.7",
        }
        if referer:
            h["Referer"] = referer
        else:
            h["Referer"] = self.home_url
        if api:
            h["Origin"] = self.site_origin
        return h

    def request(
        self,
        step: str,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        api: bool = False,
        gate_content: bool = True,
        allow_status: tuple[int, ...] = (),
        **kwargs: Any,
    ) -> httpx.Response:
        hdrs = headers or self._headers(api=api)
        t0 = time.perf_counter()
        try:
            resp = self.client.request(method, url, headers=hdrs, **kwargs)
        except httpx.HTTPError as exc:
            raise ProbeFailure(
                f"{step}: 请求失败 {type(exc).__name__}: {redact_text(str(exc))}"
            ) from exc
        elapsed = time.perf_counter() - t0
        ctype = resp.headers.get("content-type", "")
        try:
            text = resp.text[:MAX_TEXT_CHARS]
        except Exception:
            text = ""
        self.log.add(
            step,
            method,
            str(resp.url),
            resp.status_code,
            ctype,
            len(resp.content),
            elapsed,
            hops=len(resp.history),
        )
        detect_block_parts(
            resp.status_code,
            resp.headers,
            text if gate_content else "",
            step,
            http_errors=resp.status_code not in allow_status,
        )
        return resp

    def fetch_bytes(
        self,
        step: str,
        url: str,
        *,
        referer: str,
        max_bytes: int,
        byte_range: str | None = None,
    ) -> tuple[bytes, str, int | None, float, bool]:
        """流式下载单个分片/map；超过上限立刻中止，不落盘整片。"""
        hdrs = {
            "User-Agent": USER_AGENT,
            "Accept": "*/*",
            "Accept-Language": "zh-CN,zh;q=0.9,ja;q=0.8,en;q=0.7",
            "Referer": referer,
            "Origin": self.site_origin,
        }
        if byte_range:
            hdrs["Range"] = f"bytes={byte_range}"
        t0 = time.perf_counter()
        try:
            with self.client.stream("GET", url, headers=hdrs) as resp:
                status = resp.status_code
                ctype = resp.headers.get("content-type", "")
                clen_raw = resp.headers.get("content-length")
                clen = int(clen_raw) if clen_raw and clen_raw.isdigit() else None
                if status in BLOCK_HTTP_STATUS or status >= 400:
                    body = resp.read()
                    text = body[:200000].decode("utf-8", errors="replace")
                    self.log.add(
                        step,
                        "GET",
                        str(resp.url),
                        status,
                        ctype,
                        len(body),
                        time.perf_counter() - t0,
                        hops=len(resp.history),
                    )
                    detect_block_parts(status, resp.headers, text, step)
                    if status >= 500:
                        raise ProbeFailure(f"{step}: HTTP {status}")
                    raise ProbeFailure(f"{step}: HTTP {status}")
                if "text/html" in ctype.lower():
                    body = resp.read()
                    text = body[:200000].decode("utf-8", errors="replace")
                    self.log.add(
                        step,
                        "GET",
                        str(resp.url),
                        status,
                        ctype,
                        len(body),
                        time.perf_counter() - t0,
                        hops=len(resp.history),
                    )
                    detect_block_parts(status, resp.headers, text, step)
                    raise ProbeFailure(f"{step}: 分片返回 text/html（非媒体数据）")
                if clen is not None and clen > max_bytes:
                    raise ProbeFailure(
                        f"{step}: Content-Length={clen} 超过上限 {max_bytes}，已拒绝下载"
                    )
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes(chunk_size=65536):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ProbeFailure(
                            f"{step}: 已读取超过上限 {max_bytes}B，已中止下载"
                        )
                    chunks.append(chunk)
                elapsed = time.perf_counter() - t0
                data = b"".join(chunks)
                self.log.add(
                    step,
                    "GET",
                    str(resp.url),
                    status,
                    ctype,
                    len(data),
                    elapsed,
                    hops=len(resp.history),
                )
                # 分片/初始化 map 若被伪装成门禁页（即使 Content-Type 非 HTML），也要停手。
                head_probe = data[:4096]
                if re.search(rb"<html|<!doctype|just a moment|cf-challenge|turnstile|cf-turnstile|captcha", head_probe, re.I):
                    text_probe = data[:200000].decode("utf-8", errors="replace")
                    detect_block_parts(status, resp.headers, text_probe, step, http_errors=False)
                range_honored = status == 206 if byte_range else True
                return data, ctype, clen, elapsed, range_honored
        except httpx.HTTPError as exc:
            raise ProbeFailure(
                f"{step}: 下载失败 {type(exc).__name__}: {redact_text(str(exc))}"
            ) from exc

    # -------------------------- HTML / JS 发现 --------------------------

    def probe_homepage(self) -> None:
        resp = self.request("homepage", "GET", self.base_url)
        self.home_url = str(resp.url)
        p = urlsplit(self.home_url)
        self.site_origin = f"{p.scheme}://{p.netloc}"
        self.home_html = resp.text[:MAX_TEXT_CHARS]
        parsed = parse_html(self.home_html)
        self.home_anchors = parsed.anchors
        self.home_forms = parsed.forms

        framework = detect_framework(self.home_html)
        title_len = len(parsed.title or "")
        print(
            f"[homepage] status={resp.status_code} final_url={sanitize_url(self.home_url)} "
            f"bytes={len(resp.content)} title_len={title_len} framework={framework}"
        )

        # 1) 同源 JS：最多抓取少量 bundle，只读取用于发现 API 的文本。
        js_urls = select_js_urls(parsed.scripts, self.home_url, self.args.max_js)
        print(f"[homepage] script_src_count={len(parsed.scripts)} fetched_js={len(js_urls)}")
        for i, js_url in enumerate(js_urls, 1):
            sleep_polite()
            r = self.request(
                f"js#{i}",
                "GET",
                js_url,
                headers=self._headers(referer=self.home_url),
                gate_content=False,
                allow_status=(404, 410),
            )
            js_ctype = r.headers.get("content-type", "").lower()
            if "javascript" not in js_ctype and "ecmascript" not in js_ctype:
                # JS 地址若返回 HTML 门禁页，同样必须立即停止。
                detect_block_parts(
                    r.status_code,
                    r.headers,
                    r.text[:200000],
                    f"js#{i}",
                    http_errors=False,
                )
            if r.status_code in (404, 410):
                continue
            if "javascript" in js_ctype or r.text.lstrip().startswith(("function", "var ", "const ", "/*", "!function", "(function", "window.")):
                self.js_texts.append((js_url, r.text[:MAX_TEXT_CHARS]))
            else:
                self.js_texts.append((js_url, r.text[:MAX_TEXT_CHARS]))

        combined = self.home_html + "\n" + "\n".join(t for _, t in self.js_texts)
        self.api_candidates = discover_api_candidates(combined, self.site_origin)
        print(f"[discovery] api_candidates={len(self.api_candidates)}")
        for c in self.api_candidates[:8]:
            print(f"  - score={c['score']} url={sanitize_url(c['url'])}")

    # -------------------------- 检索 --------------------------

    def build_search_spec(self) -> "SearchSpec":
        args = self.args
        if args.search_url:
            url = args.search_url
            had_query = "{query}" in url
            had_page = "{page}" in url
            url = url.replace("{query}", quote(args.query, safe="")).replace("{page}", str(args.page))
            params: dict[str, str] = {}
            if not had_query:
                params[args.query_param] = args.query
            if not had_page:
                params[args.page_param] = str(args.page)
            return SearchSpec("GET", url, params=params, source="cli")

        # 1) HTML 表单优先
        for form in self.home_forms:
            spec = build_search_from_form(form, self.home_url, args)
            if spec is not None:
                return spec

        # 2) JS/HTML 中发现的搜索接口（检索优先同源，避免误用第三方搜索/跳转链接）
        scored: list[tuple[int, "SearchSpec"]] = []
        site_host = urlsplit(self.site_origin).netloc.lower()
        for c in self.api_candidates:
            if urlsplit(c["url"]).netloc.lower() != site_host:
                continue
            spec = build_search_from_candidate(c, self.site_origin, args)
            if spec is not None:
                scored.append((c["score"], spec))
        if scored:
            scored.sort(key=lambda x: x[0], reverse=True)
            return scored[0][1]

        # 3) 最后兜底：只发一次 GET /api/search，不进行多端点轮询。
        url = urljoin(self.site_origin + "/", "/api/search")
        return SearchSpec(
            "GET",
            url,
            params={args.query_param: args.query, args.page_param: str(args.page)},
            source="fallback",
        )

    def run_search(self) -> tuple[str, Any, int, str]:
        spec = self.build_search_spec()
        print(f"[search] endpoint={sanitize_url(spec.url)} method={spec.method} source={spec.source}")
        params = dict(spec.params)
        if spec.method.upper() == "POST":
            url = merge_query(spec.url, params)
            body = dict(spec.json_body or spec.form_body or {})
            print(
                f"[search] body_params={sorted(safe_field_key(k) for k in body.keys())} "
                "headers=UA,Accept,Accept-Language,Referer,Origin"
            )
            headers = self._headers(
                referer=self.home_url,
                accept="application/json, text/plain, */*",
                api=True,
            )
            sleep_polite()
            if spec.json_body is not None:
                resp = self.request("search", "POST", url, headers=headers, api=True, json=body)
            else:
                resp = self.request("search", "POST", url, headers=headers, api=True, data=body)
        else:
            url = merge_query(spec.url, params)
            print(
                f"[search] query_params={sorted(safe_field_key(k) for k in params.keys())} "
                "headers=UA,Accept,Accept-Language,Referer,Origin"
            )
            headers = self._headers(referer=self.home_url, accept="application/json, text/plain, */*", api=True)
            sleep_polite()
            resp = self.request("search", "GET", url, headers=headers, api=True)
        self.search_url = str(resp.url)

        ctype = resp.headers.get("content-type", "").lower()
        text = resp.text[:MAX_TEXT_CHARS]
        data: Any = None
        mode = "html"
        if "json" in ctype or text.lstrip().startswith(("{", "[")):
            try:
                data = json.loads(text)
                mode = "json"
            except Exception:
                data = None
        if data is None:
            embedded = extract_embedded_json(text)
            if embedded:
                data = embedded[0][1]
                mode = "json(embedded)"
        return mode, data, resp.status_code, text

    # -------------------------- 播放链路 --------------------------

    def choose_target_and_detail(self, mode: str, data: Any, text: str) -> tuple[str, str]:
        """返回 (detail_url, direct_m3u8_url)。不打印真实 id/title。"""
        detail_url = ""
        m3u8_direct = ""
        item: dict[str, Any] | None = None
        item_id = ""
        item_code = ""

        if mode.startswith("json"):
            _, items = find_list_of_dicts(data)
            if items:
                first = items[0]
                if isinstance(first, dict):
                    item = first
                    print(f"[search] items={len(items)} schema_source=json")
                    print_schema(data, items)
                    self._print_role_hints(items)
                    detail_url, m3u8_direct, item_id, item_code = extract_target_from_item(first)
                else:
                    print(f"[search] items={len(items)} schema_source=json_scalar_list")
                    if items and isinstance(items[0], (str, int)) and str(items[0]).strip():
                        item_id = str(items[0]).strip()
            else:
                raise ProbeFailure("检索 JSON 中未找到列表字段")
        else:
            anchors = [a for a in parse_html(text).anchors if is_play_link(a.get("href", ""))]
            print(f"[search] items={len(anchors)} schema_source=html")
            self._print_html_item_schema(anchors)
            if not anchors:
                if re.search(r"""type\s*=\s*["']?password["']?""", text or "", re.I):
                    raise ProbeBlocked(
                        "search: login_wall",
                        status=200,
                        evidence="password form in search response",
                    )
                raise ProbeFailure("搜索结果 HTML 中未找到可识别的播放/详情链接")
            a = anchors[0]
            detail_url = join_url(self.search_url or self.home_url, a["href"])
            item_id = extract_id_from_href(a["href"])

        if m3u8_direct:
            self.selected_id = item_id or item_code
            return "", m3u8_direct

        if detail_url:
            self.selected_id = item_id or item_code or extract_id_from_href(detail_url)
            return join_url(self.search_url or self.home_url, detail_url), ""

        if not item_id and item_code:
            item_id = item_code
        if not item_id:
            raise ProbeFailure("未能从首条结果中提取播放 ID 或详情 URL")
        self.selected_id = item_id

        template = self.args.detail_url_template or self.derive_detail_template()
        if not template:
            # 单次详情请求的保守兜底；若站点使用其他路径，会清晰失败并提示手动模板。
            template = "/video/{id}"
            print("[chain] detail_template_fallback=/video/{id} (未从首页/JS 发现模板)")
        filled = (
            template.replace("{code}", quote(str(item_code or item_id), safe=""))
            .replace("{id}", quote(str(item_id), safe=""))
        )
        print(f"[chain] detail_template={sanitize_url(join_url(self.site_origin + '/', template))}")
        return join_url(self.site_origin + "/", filled), ""

    def derive_detail_template(self) -> str:
        counts: dict[str, int] = {}
        blobs = [a.get("href", "") for a in self.home_anchors]
        for _, t in self.js_texts:
            blobs.extend(re.findall(r"""["'`]([^"'`\s]{3,200})["'`]""", normalize_escaped(t)))
        for raw in blobs:
            cand = template_from_playlikepath(raw)
            if cand:
                counts[cand] = counts.get(cand, 0) + 1
        # 也接受显式带 {id}/${id}/:id 的模板字符串
        for _, t in self.js_texts:
            for m in re.finditer(
                r"""["'`]([^"'`\s]*(?:play|video|watch|vod|detail)[^"'`\s]*(?:\$\{|/|:)[^"'`\s]*)["'`]""",
                normalize_escaped(t),
                re.I,
            ):
                raw = m.group(1)
                if re.search(r"(?:\$\{[^}]+\}|\{[^}]+\}|:id)$", raw) or re.search(
                    r"(?:play|video|watch|vod|detail)[/_].*(?:\$\{|\{|:)", raw, re.I
                ):
                    tpl = re.sub(r"\$\{[^}]+\}|\{[^}]+\}|:id", "{id}", raw)
                    if tpl.count("{id}") == 1 and STATIC_EXT_RE.search(tpl) is None:
                        counts[tpl] = counts.get(tpl, 0) + 1
        if not counts:
            return ""
        # 优先包含 play/video 的模板，再按出现频次排序
        best = sorted(
            counts.items(),
            key=lambda kv: (
                -int(bool(re.search(r"play|video|watch|vod|detail", kv[0], re.I))),
                -kv[1],
                len(kv[0]),
            ),
        )[0][0]
        return best

    def fetch_detail(self, detail_url: str) -> tuple[str, Any, str]:
        headers = self._headers(referer=self.search_url or self.home_url)
        sleep_polite()
        resp = self.request("detail", "GET", detail_url, headers=headers)
        self.detail_url = str(resp.url)
        ctype = resp.headers.get("content-type", "").lower()
        text = resp.text[:MAX_TEXT_CHARS]
        print(
            f"[detail] status={resp.status_code} ctype={ctype.split(';')[0] or '-'} "
            f"bytes={len(resp.content)} url={sanitize_url(self.detail_url)}"
        )
        data: Any = None
        if "json" in ctype or text.lstrip().startswith(("{", "[")):
            try:
                data = json.loads(text)
            except Exception:
                data = None
        if data is not None:
            print_json_summary(data, label="detail")
        return self.detail_url, data, text

    def discover_m3u8(self, detail_url: str, data: Any, text: str) -> str:
        found = extract_m3u8_urls(text, detail_url)
        if data is not None:
            found.extend(extract_m3u8_urls_from_json(data, detail_url))
        found = list(dict.fromkeys(found))
        if found:
            chosen = choose_m3u8(found)
            print(f"[chain] m3u8_found={len(found)} chosen={sanitize_url(chosen)}")
            return chosen

        if re.search(r"""type\s*=\s*["']?password["']?""", text or "", re.I) and re.search(
            r"login|sign in|登录|ログイン", text or "", re.I
        ):
            raise ProbeBlocked("detail: login_wall", status=200, evidence="password form without m3u8")

        if not getattr(self.args, "allow_player_api", False):
            raise ProbeFailure(
                "详情页未直出 .m3u8；默认不追加播放信息 API 请求（保持 1 个播放信息请求预算）。"
                "如确认需二次 API，请加 --allow-player-api。"
            )

        # 详情页没有直出 m3u8 时，额外调用 1 个从 JS/页面里发现的播放信息 API（需显式授权）。
        api_specs = []
        for c in discover_api_candidates(text + "\n" + "\n".join(t for _, t in self.js_texts), self.site_origin):
            u = c["url"]
            if re.search(r"play|source|m3u8|hls|video", u, re.I) and not re.search(r"search|login|register", u, re.I):
                api_specs.append(c)
        api_specs.sort(key=lambda c: c["score"], reverse=True)
        for c in api_specs[:1]:
            u = fill_id_placeholders(c["url"], self.extract_current_id())
            if not u or sanitize_url(u) == sanitize_url(detail_url):
                continue
            print(f"[chain] player_api={sanitize_url(u)}")
            sleep_polite()
            r = self.request(
                "player",
                "GET",
                u,
                headers=self._headers(
                    referer=detail_url,
                    accept="application/json, text/plain, */*",
                    api=True,
                ),
                api=True,
            )
            ptxt = r.text[:MAX_TEXT_CHARS]
            pdata = None
            if "json" in r.headers.get("content-type", "").lower() or ptxt.lstrip().startswith(("{", "[")):
                try:
                    pdata = json.loads(ptxt)
                except Exception:
                    pdata = None
            more = extract_m3u8_urls(ptxt, u)
            if pdata is not None:
                more.extend(extract_m3u8_urls_from_json(pdata, u))
            if more:
                chosen = choose_m3u8(list(dict.fromkeys(more)))
                print(f"[chain] m3u8_from_player_api={sanitize_url(chosen)}")
                return chosen
        raise ProbeFailure("详情页/播放信息接口中未找到 .m3u8 地址")

    def extract_current_id(self) -> str:
        # 仅用于替换 API 模板占位符；不打印。
        if self.selected_id:
            return self.selected_id
        # 从详情 URL 末段/查询参数中提取
        if not self.detail_url:
            return ""
        p = urlsplit(self.detail_url)
        q = dict(parse_qsl(p.query))
        for k in ("id", "vid", "video_id", "v"):
            if q.get(k):
                return q[k]
        m = re.search(r"/(?:video|play|watch|vod|detail|v)/([^/?#]+)", p.path, re.I)
        if m:
            return m.group(1)
        return p.path.rstrip("/").split("/")[-1] if p.path.rstrip("/") else ""

    # -------------------------- 输出脱敏结构 --------------------------

    def _print_role_hints(self, items: list[Any]) -> None:
        roles = {
            "code": re.compile(r"(?:^|\.)(?:code|bango|number|product_?code|dvd_?id|fanhao|番号)$", re.I),
            "title": re.compile(r"title|subject|名称|标题", re.I),
            "actress": re.compile(r"actress|actor|cast|performer|star|model|女优|出演", re.I),
            "date": re.compile(r"date|release|publish|time|day|日期|发行", re.I),
            "cover": re.compile(r"cover|image|img|poster|thumb|pic|photo|封面|画像", re.I),
            "play_id": re.compile(r"(?:^|\.)(?:id|vid|video_?id|play_?id|uuid|slug|key|token)$", re.I),
            "play_url": re.compile(r"(?:^|\.)(?:play_?url|video_?url|detail_?url|url|link|href|path|permalink)$", re.I),
        }
        keys: list[str] = []
        first_vals: dict[str, Any] = {}
        for item in items[:20]:
            if not isinstance(item, dict):
                continue
            for k, v in iter_item_fields(item):
                if k not in first_vals:
                    keys.append(k)
                    first_vals[k] = v
        if not keys:
            return
        print("[field_roles]")
        any_role = False
        for role, pat in roles.items():
            hit = next((k for k in keys if pat.search(k)), None)
            if hit:
                any_role = True
                print(f"  {role}: key={safe_field_key(hit)} placeholder={placeholder(first_vals.get(hit))}")
        if not any_role:
            print("  (未按常见命名匹配到角色字段，见上方字段表)")

    def _print_html_item_schema(self, anchors: list[dict[str, Any]]) -> None:
        rows: dict[str, list[str]] = {}
        for a in anchors[:20]:
            attrs = a.get("attrs", {})
            for k, v in attrs.items():
                if k == "href":
                    rows.setdefault("href", []).append(placeholder_url(v))
                elif k.startswith("data-"):
                    rows.setdefault(safe_field_key(k), []).append(placeholder(v))
        if rows:
            print("[fields] html_item_attributes")
            print("| key | type | placeholder |")
            print("| --- | --- | --- |")
            for k, vals in list(rows.items())[:30]:
                print(f"| {k} | html_attr | {vals[0] if vals else '-'} |")

    # -------------------------- 主流程 --------------------------

    def run(self) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        self.probe_homepage()
        mode, data, status, search_text = self.run_search()
        summary["search_mode"] = mode
        summary["search_status"] = status
        self._print_search_meta(data)
        if not self.args.probe_hls:
            print("[hls] skipped by --no-probe-hls (仅首页/JS 与检索查询)")
            return summary

        detail_url, direct_m3u8 = self.choose_target_and_detail(mode, data, search_text)
        if direct_m3u8:
            m3u8_url = direct_m3u8
            print(f"[chain] direct_m3u8={sanitize_url(m3u8_url)}")
            self.detail_url = self.search_url
        else:
            detail_url, detail_data, detail_text = self.fetch_detail(detail_url)
            m3u8_url = self.discover_m3u8(detail_url, detail_data, detail_text)

        self.m3u8_url = m3u8_url
        summary["detail_url"] = sanitize_url(self.detail_url)
        summary["m3u8_url"] = sanitize_url(m3u8_url)

        hls_summary = self.probe_hls(m3u8_url)
        summary.update(hls_summary)
        return summary

    def _print_search_meta(self, data: Any) -> None:
        if data is None:
            return
        meta = collect_pagination_meta(data)
        if meta:
            print("[pagination]")
            for k, v in list(meta.items())[:20]:
                print(f"  {k} = {v}")

    # -------------------------- HLS 探针 --------------------------

    def probe_hls(self, m3u8_url: str) -> dict[str, Any]:
        result: dict[str, Any] = {}
        headers = self._headers(
            referer=self.detail_url or self.search_url or self.home_url,
            accept="application/vnd.apple.mpegurl, application/x-mpegURL, text/plain, */*",
        )
        sleep_polite()
        resp = self.request("m3u8", "GET", m3u8_url, headers=headers)
        playlist_url = str(resp.url)
        text = resp.text.lstrip("\ufeff")
        if "#EXTM3U" not in text:
            raise ProbeFailure("m3u8 响应中缺少 #EXTM3U 标记")
        parsed = parse_m3u8(text, playlist_url)
        assert_unencrypted(parsed)
        print(
            f"[m3u8] status={resp.status_code} ctype={resp.headers.get('content-type','').split(';')[0] or '-'} "
            f"bytes={len(resp.content)} version={parsed.get('version') or '-'} "
            f"type={parsed['type']} target_duration={parsed.get('target_duration') or '-'} "
            f"endlist={parsed.get('endlist', False)}"
        )
        print(f"[m3u8] encryption=none clear_key_tags={parsed.get('clear_key_tags', 0)}")

        media_parsed = parsed
        chosen_variant: dict[str, Any] | None = None
        if parsed["type"] == "master":
            variants = parsed["variants"]
            print(f"[m3u8] variants={len(variants)}")
            print("| idx | resolution | bandwidth_bps | codecs | frame_rate | uri |")
            print("| --- | --- | ---: | --- | ---: | --- |")
            for i, v in enumerate(variants[:20]):
                print(
                    f"| {i} | {v.get('RESOLUTION') or '-'} | {v.get('BANDWIDTH') or '-'} | "
                    f"{v.get('CODECS') or '-'} | {v.get('FRAME-RATE') or '-'} | "
                    f"{sanitize_url(v['url'])} |"
                )
            chosen_variant = choose_variant(variants, self.args.variant_height)
            if chosen_variant is None:
                raise ProbeFailure("Master Playlist 中未找到可用清晰度")
            print(
                f"[m3u8] chosen_variant resolution={chosen_variant.get('RESOLUTION') or '-'} "
                f"bandwidth={chosen_variant.get('BANDWIDTH') or '-'} "
                f"uri={sanitize_url(chosen_variant['url'])}"
            )
            result["variant_resolution"] = chosen_variant.get("RESOLUTION") or ""
            result["variant_bandwidth"] = chosen_variant.get("BANDWIDTH") or ""
            sleep_polite()
            vheaders = self._headers(
                referer=playlist_url,
                accept="application/vnd.apple.mpegurl, application/x-mpegURL, text/plain, */*",
            )
            vresp = self.request("m3u8_variant", "GET", chosen_variant["url"], headers=vheaders)
            media_url = str(vresp.url)
            media_text = vresp.text.lstrip("\ufeff")
            if "#EXTM3U" not in media_text:
                raise ProbeFailure("清晰度子播放列表缺少 #EXTM3U")
            media_parsed = parse_m3u8(media_text, media_url)
            assert_unencrypted(media_parsed)
            print(
                f"[m3u8] media_url={sanitize_url(media_url)} segments={len(media_parsed['segments'])} "
                f"maps={len(media_parsed['maps'])} encryption=none"
            )
        else:
            media_url = playlist_url

        if media_parsed["keys"]:
            print(f"[m3u8] key_tags={len(media_parsed['keys'])} all_method_none=true")
        maps = media_parsed["maps"]
        map_bytes = b""
        map_info: dict[str, Any] | None = None
        if maps:
            m = maps[0]
            if not m.get("url"):
                raise ProbeFailure("#EXT-X-MAP 缺少 URI")
            if m.get("byterange"):
                rng = parse_byterange(m["byterange"])
                mrange = f"{rng[0]}-{rng[1]}" if rng else None
            else:
                mrange = None
            sleep_polite()
            map_bytes, mctype, mclen, _mt, _mhon = self.fetch_bytes(
                "hls_map",
                m["url"],
                referer=media_url,
                max_bytes=MAX_MAP_BYTES,
                byte_range=mrange,
            )
            map_info = sniff_bytes(map_bytes, ext_from_url(m["url"]))
            print(
                f"[hls_map] ext={ext_from_url(m['url']) or '(none)'} ctype={mctype.split(';')[0] or '-'} "
                f"bytes={len(map_bytes)} head16={map_info['head16_hex']} format={map_info['format']} "
                f"first_box={map_info['first_box'] or '-'}"
            )
            result["map_format"] = map_info["format"]
            result["map_first_box"] = map_info["first_box"]
        else:
            print("[hls_map] absent (ordinary TS or non-fMP4 playlist)")

        segments = media_parsed["segments"]
        if not segments:
            raise ProbeFailure("媒体播放列表中没有分片")
        seg_index = len(segments) // 2
        seg = segments[seg_index]
        seg_ext = ext_from_url(seg["url"])
        seg_range = None
        if seg.get("byterange"):
            rng = parse_byterange(seg["byterange"])
            seg_range = f"{rng[0]}-{rng[1]}" if rng else None
        max_bytes = int(self.args.max_segment_mb * 1024 * 1024)
        sleep_polite()
        seg_bytes, sctype, sclen, _st, range_ok = self.fetch_bytes(
            "hls_segment",
            seg["url"],
            referer=media_url,
            max_bytes=max_bytes,
            byte_range=seg_range,
        )
        sniff = sniff_bytes(seg_bytes, seg_ext)
        print(
            f"[segment] index={seg_index}/{len(segments)} ext={seg_ext or '(none)'} "
            f"duration={seg.get('duration') or '-'} ctype={sctype.split(';')[0] or '-'} "
            f"content_length={sclen if sclen is not None else '-'} bytes={len(seg_bytes)} "
            f"range_honored={range_ok} url={sanitize_url(seg['url'])}"
        )
        print(
            f"[sniff] format={sniff['format']} disguised={sniff['disguised']} "
            f"ts_sync={sniff['ts_sync']} ts_offset={sniff['ts_offset']} "
            f"ts_stride={sniff['ts_stride']} ts_m2ts={sniff['ts_m2ts']} "
            f"ts_stride_188={sniff['ts_stride_188']} first_box={sniff['first_box'] or '-'} "
            f"head16_hex={sniff['head16_hex']}"
        )
        print(
            f"[sniff] head512_hex_prefix={seg_bytes[:32].hex()} "
            f"head512_ts_sync_hits={sniff['ts_sync_hits']} "
            f"head512_size={min(len(seg_bytes), 512)}"
        )
        result["segment_ext"] = seg_ext or "(none)"
        result["segment_ctype"] = sctype.split(";")[0].lower()
        result["segment_bytes"] = len(seg_bytes)
        result["segment_format"] = sniff["format"]
        result["segment_disguised"] = sniff["disguised"]

        decode_summary, face_summary = self.verify_decode_and_cleanup(
            seg_bytes=seg_bytes,
            map_bytes=map_bytes,
            seg_ext=seg_ext,
            m3u8_duration=seg.get("duration"),
        )
        result.update(decode_summary)
        if face_summary is not None:
            result["face"] = face_summary
        return result

    def verify_decode_and_cleanup(
        self,
        *,
        seg_bytes: bytes,
        map_bytes: bytes,
        seg_ext: str,
        m3u8_duration: float | None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        suffix = seg_ext if re.match(r"^\.[A-Za-z0-9]{1,8}$", seg_ext or "") else ".bin"
        tmpdir = Path(tempfile.mkdtemp(prefix="manko_probe_"))
        tmp_path: Path | None = None
        neutral_path: Path | None = None
        decode_summary: dict[str, Any] = {}
        face_summary: dict[str, Any] | None = None
        try:
            tmp_path = tmpdir / f"sample{suffix}"
            payload = (map_bytes + seg_bytes) if map_bytes else seg_bytes
            tmp_path.write_bytes(payload)
            tools = decode_tools_status()
            print(f"[decode] tools {tools}")
            original_suffix_ok = True
            try:
                decoded = decode_from_file(tmp_path)
            except ProbeFailure as first_exc:
                original_suffix_ok = False
                if suffix == ".bin":
                    raise
                # 同一份字节改用中性后缀重试，用于区分“内容本身不可解码”和“误导后缀触发嗅探失败”。
                neutral_path = tmpdir / "sample.bin"
                neutral_path.write_bytes(payload)
                try:
                    decoded = decode_from_file(neutral_path)
                except ProbeFailure as neutral_exc:
                    raise ProbeFailure(
                        f"原后缀({suffix})与中性后缀(.bin)均解码失败：{first_exc} | {neutral_exc}"
                    ) from neutral_exc
                print("[decode] original_suffix_failed=true neutral_suffix_decoded=true")
            if decoded["frames"] <= 0 or decoded["width"] <= 0 or decoded["height"] <= 0:
                raise ProbeFailure(
                    f"解码结果无效：frames={decoded['frames']} "
                    f"width={decoded['width']} height={decoded['height']}"
                )
            decode_suffix = ".bin(neutral)" if not original_suffix_ok else suffix
            fps_known = bool(decoded.get("fps_known"))
            duration = decoded.get("duration")
            duration_diff = None
            if duration is not None and m3u8_duration:
                duration_diff = round(abs(float(duration) - float(m3u8_duration)), 3)
            fps_text = f"{decoded['fps']:.3f}" if fps_known else "unknown"
            duration_text = f"{duration:.3f}s" if duration is not None else "unknown"
            print(
                f"[decode] backend={decoded['backend']} suffix={decode_suffix} "
                f"width={decoded['width']} height={decoded['height']} frames={decoded['frames']} "
                f"truncated={decoded.get('truncated', False)} "
                f"fps={fps_text} duration={duration_text} "
                f"m3u8_segment_duration={m3u8_duration if m3u8_duration is not None else '-'} "
                f"duration_diff_s={duration_diff if duration_diff is not None else '-'} "
                f"elapsed={decoded['elapsed']:.3f}s"
            )
            decode_summary = {
                "decode_backend": decoded["backend"],
                "width": decoded["width"],
                "height": decoded["height"],
                "frames": decoded["frames"],
                "truncated": bool(decoded.get("truncated", False)),
                "fps": round(decoded["fps"], 3) if fps_known else None,
                "fps_known": fps_known,
                "duration": round(float(duration), 3) if duration is not None else None,
                "decode_elapsed_s": round(decoded["elapsed"], 3),
                "original_suffix_decoded": original_suffix_ok,
            }
            if duration_diff is not None:
                decode_summary["duration_diff_s"] = duration_diff
            if self.args.check_face:
                frame = decoded.get("mid_frame")
                if frame is None:
                    frame = decoded.get("first_frame")
                if frame is None:
                    raise ProbeFailure("没有可供人脸检出的解码帧")
                face_summary = run_face_check(frame)
                decode_summary["face"] = face_summary
        finally:
            for p in (tmp_path, neutral_path):
                if p is not None:
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
            shutil.rmtree(tmpdir, ignore_errors=True)
            residual = tmpdir.exists()
            print(f"[cleanup] temp_segment_dir_removed={not residual}")
            if residual:
                raise ProbeFailure(f"临时目录未清理成功：{tmpdir}")
        return decode_summary, face_summary


@dataclass
class SearchSpec:
    method: str
    url: str
    params: dict[str, str] = field(default_factory=dict)
    form_body: dict[str, str] | None = None
    json_body: dict[str, Any] | None = None
    source: str = ""


# ---------------------------------------------------------------------------
# HTML 解析与 API 发现
# ---------------------------------------------------------------------------


class PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.scripts: list[dict[str, str]] = []
        self.anchors: list[dict[str, Any]] = []
        self.forms: list[dict[str, Any]] = []
        self._in_title = False
        self._title_buf: list[str] = []
        self._in_script = False
        self._script_attrs: dict[str, str] = {}
        self._script_buf: list[str] = []
        self._cur_anchor: dict[str, Any] | None = None
        self._anchor_buf: list[str] = []
        self._cur_form: dict[str, Any] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        amap = {k.lower(): (v if v is not None else "") for k, v in attrs}
        if tag == "title":
            self._in_title = True
            self._title_buf = []
        elif tag == "script":
            self._in_script = True
            self._script_attrs = amap
            self._script_buf = []
        elif tag == "a":
            self._cur_anchor = {"href": amap.get("href", ""), "attrs": amap, "text": ""}
            self._anchor_buf = []
        elif tag == "form":
            self._cur_form = {
                "action": amap.get("action", ""),
                "method": amap.get("method", "get"),
                "inputs": [],
                "attrs": amap,
            }
        elif tag in {"input", "select", "textarea"} and self._cur_form is not None:
            self._cur_form["inputs"].append(amap)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "title" and self._in_title:
            self.title = "".join(self._title_buf).strip()
            self._in_title = False
        elif tag == "script" and self._in_script:
            self.scripts.append(
                {
                    "src": self._script_attrs.get("src", ""),
                    "type": self._script_attrs.get("type", ""),
                    "text": "".join(self._script_buf),
                }
            )
            self._in_script = False
            self._script_attrs = {}
            self._script_buf = []
        elif tag == "a" and self._cur_anchor is not None:
            self._cur_anchor["text"] = "".join(self._anchor_buf).strip()
            self.anchors.append(self._cur_anchor)
            self._cur_anchor = None
            self._anchor_buf = []
        elif tag == "form" and self._cur_form is not None:
            self.forms.append(self._cur_form)
            self._cur_form = None

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_buf.append(data)
        if self._in_script:
            self._script_buf.append(data)
        if self._cur_anchor is not None:
            self._anchor_buf.append(data)


def parse_html(text: str) -> PageParser:
    p = PageParser()
    try:
        p.feed(text or "")
        p.close()
    except Exception:
        pass
    return p


def detect_framework(html: str) -> str:
    markers = [
        ("Next.js", "__NEXT_DATA__|/_next/"),
        ("Nuxt", "__NUXT__|/_nuxt/"),
        ("Vite", "/@vite/|type=\"module\""),
        ("React", "react-dom|__REACT_DEVTOOLS"),
        ("Vue", "vue(?:\.runtime)?(?:\.min)?\.js|data-v-"),
        ("WordPress", "wp-content|wp-json"),
        ("Laravel", "laravel_session|csrf-token"),
    ]
    hits = [name for name, pat in markers if re.search(pat, html or "", re.I)]
    return "/".join(hits) if hits else "unknown"


def select_js_urls(scripts: list[dict[str, str]], base_url: str, limit: int) -> list[str]:
    scored: list[tuple[int, str]] = []
    seen: set[str] = set()
    base_host = urlsplit(base_url).netloc.lower()
    for s in scripts:
        src = (s.get("src") or "").strip()
        if not src:
            continue
        u = join_url(base_url, src)
        if urlsplit(u).netloc.lower() != base_host:
            continue
        if u in seen:
            continue
        seen.add(u)
        low = u.lower()
        score = 0
        for kw, w in (
            ("app", 6),
            ("main", 5),
            ("index", 4),
            ("search", 4),
            ("video", 4),
            ("player", 4),
            ("play", 3),
            ("chunk", 1),
            ("vendor", -2),
            ("polyfill", -4),
            ("analytics", -8),
            ("gtag", -8),
            ("recaptcha", -8),
            ("turnstile", -8),
        ):
            if kw in low:
                score += w
        if low.endswith((".js", ".mjs")):
            score += 2
        scored.append((score, u))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [u for _, u in scored[:limit]]


def build_search_from_form(form: dict[str, Any], page_url: str, args: argparse.Namespace) -> "SearchSpec | None":
    action = (form.get("action") or "").strip()
    if action.lower().startswith("javascript:"):
        return None
    method = (form.get("method") or "get").upper()
    inputs = form.get("inputs") or []
    names = [str(i.get("name", "")).strip() for i in inputs if str(i.get("name", "")).strip()]
    qpat = re.compile(r"^(?:q|kw|keyword|query|search|wd|s|word|key|k)$|search|keyword|query", re.I)
    ppat = re.compile(r"^(?:page|p|pg|pageNo|page_no|current)$", re.I)
    qkey = next((n for n in names if qpat.search(n)), "")
    if not qkey:
        for i in inputs:
            if (i.get("type") or "text").lower() in {"text", "search"} and i.get("name"):
                qkey = str(i["name"]).strip()
                break
    if not qkey:
        return None
    pkey = next((n for n in names if ppat.search(n)), args.page_param)
    hidden = {}
    for i in inputs:
        t = (i.get("type") or "").lower()
        n = str(i.get("name", "")).strip()
        if t == "hidden" and n:
            hidden[n] = str(i.get("value", ""))
    url = join_url(page_url, action or page_url)
    if method == "POST":
        body = dict(hidden)
        body[qkey] = args.query
        if pkey:
            body[pkey] = str(args.page)
        return SearchSpec("POST", url, form_body=body, source="form")
    params = dict(hidden)
    params[qkey] = args.query
    if pkey:
        params[pkey] = str(args.page)
    else:
        params[args.page_param] = str(args.page)
    return SearchSpec("GET", url, params=params, source="form")


def discover_api_candidates(text: str, origin: str) -> list[dict[str, Any]]:
    text = normalize_escaped(text or "")
    if len(text) > 4_000_000:
        text = text[:4_000_000]
    out: dict[str, dict[str, Any]] = {}
    # 直接出现在 fetch/axios 参数、或字符串字面量里的 /api、/search、/play 路径。
    patterns = [
        re.compile(r"""(?:fetch|axios\.(?:get|post|put)|\.get|\.post|request)\(\s*["'`]([^"'`\s]{2,300})["'`]""", re.I),
        re.compile(r"""["'`]((?:https?:)?//[^"'`\s<>\\]{4,300}|/[A-Za-z0-9_\-./:{}$%]+(?:\?[^"'`\s<>\\]*)?)["'`]"""),
    ]
    for pat in patterns:
        for m in pat.finditer(text):
            raw = m.group(1).strip()
            if not raw or raw.startswith(("#", "javascript:", "data:", "mailto:")):
                continue
            if STATIC_EXT_RE.search(raw):
                continue
            low = raw.lower()
            if not re.search(r"api|search|video|play|list|vod|ajax|source|hls|m3u8|detail", low):
                continue
            if re.search(
                r"login|register|captcha|turnstile|analytics|gtag|/ads?/|banner|"
                r"googleapis|gstatic|google\.|facebook|twitter|youtube|doubleclick|"
                r"jsdelivr|unpkg|cdnjs|cloudflare",
                low,
            ):
                continue
            u = join_url(origin + "/", raw)
            snippet = text[max(0, m.start() - 220) : min(len(text), m.end() + 260)]
            score = 0
            for kw, w in (
                ("search", 10),
                ("api", 7),
                ("video", 4),
                ("play", 4),
                ("list", 3),
                ("detail", 2),
                ("hls", 2),
                ("m3u8", 2),
                ("vod", 2),
            ):
                if kw in low:
                    score += w
            if raw.count("{") + raw.count("$") > 0:
                score += 2
            if raw.startswith("/"):
                score += 1
            if u not in out or score > out[u]["score"]:
                out[u] = {"url": u, "raw": raw, "score": score, "snippet": snippet}
    # 额外抓取相对路径形式（没有引号、出现在代码里的 /api/search 等）
    for m in re.finditer(r"(?<![\w/])(/(?:api|ajax|v\d+)/[A-Za-z0-9_\-./:{}$%]{2,200})", text, re.I):
        raw = m.group(1)
        if STATIC_EXT_RE.search(raw):
            continue
        u = join_url(origin + "/", raw)
        snippet = text[max(0, m.start() - 180) : min(len(text), m.end() + 220)]
        score = 5 + (10 if "search" in raw.lower() else 0)
        if u not in out or score > out[u]["score"]:
            out[u] = {"url": u, "raw": raw, "score": score, "snippet": snippet}
    return sorted(out.values(), key=lambda c: (-c["score"], len(c["url"])))


def infer_param_names(snippet: str, args: argparse.Namespace) -> tuple[str, str]:
    qpat = re.compile(
        r"""(?:searchParams\.(?:set|get)\(|["']?)(q|kw|keyword|query|wd|s|word|search|key)["']?\s*[:=]""",
        re.I,
    )
    ppat = re.compile(
        r"""(?:searchParams\.(?:set|get)\(|["']?)(page|p|pg|pageNo|page_no|current)["']?\s*[:=]""",
        re.I,
    )
    qm = qpat.search(snippet or "")
    pm = ppat.search(snippet or "")
    qkey = qm.group(1) if qm else args.query_param
    pkey = pm.group(1) if pm else args.page_param
    return qkey, pkey


def build_search_from_candidate(candidate: dict[str, Any], origin: str, args: argparse.Namespace) -> "SearchSpec | None":
    raw = candidate.get("raw") or ""
    low = raw.lower()
    if not re.search(r"search", low) and not (re.search(r"api", low) and re.search(r"video|list|play", low)):
        return None
    snippet = candidate.get("snippet") or ""
    qkey, pkey = infer_param_names(snippet, args)
    method = "POST" if re.search(r"\.post\s*\(|method\s*:\s*[\"']post[\"']|method\s*=\s*[\"']post[\"']", snippet, re.I) else "GET"
    is_json = bool(re.search(r"json\.stringify|application/json|json\s*:", snippet, re.I))

    url = candidate["url"]
    # 显式占位符（/search/{query}、/search/${query}、:query 等）替换为真实查询词。
    had_query = False
    had_page = False
    for ph in ("{query}", "${query}", ":query", "{keyword}", "${keyword}", "{page}", "${page}", ":page"):
        if ph in url:
            if "page" in ph:
                url = url.replace(ph, str(args.page))
                had_page = True
            else:
                url = url.replace(ph, quote(args.query, safe=""))
                had_query = True
    # 去掉反引号拼接/空查询值留下的尾巴
    url = re.sub(r"[?&](?:q|keyword|query|wd|s)=$", "", url)
    url = url.replace("/undefined", "").replace("//?", "/?")

    params: dict[str, Any] = {}
    body: dict[str, Any] = {}
    if method == "POST":
        body[qkey] = args.query
        body[pkey] = args.page
        if is_json:
            return SearchSpec("POST", url, json_body=body, source="js")
        return SearchSpec("POST", url, form_body=body, source="js")
    if not had_query:
        params[qkey] = args.query
    if not had_page:
        params[pkey] = str(args.page)
    return SearchSpec("GET", url, params=params, source="js")


def template_from_playlikepath(raw: str) -> str:
    raw = (raw or "").strip()
    if not raw or raw.startswith(("#", "javascript:", "data:", "mailto:")):
        return ""
    if STATIC_EXT_RE.search(raw):
        return ""
    if not re.search(r"/(?:video|play|watch|vod|detail|movie|av|v)/|(?:[?&](?:id|vid|video_id|v)=)", raw, re.I):
        return ""
    p = urlsplit(raw)
    path = p.path
    query = p.query
    # 把 id 类片段替换为 {id}
    path2 = re.sub(
        r"(/(?:video|play|watch|vod|detail|movie|av|v)/)([^/?#]+)(?=/|$)",
        r"\1{id}",
        path,
        flags=re.I,
    )
    path2 = re.sub(r"/[0-9a-fA-F]{8}-[0-9a-fA-F-]{16,}(?=/|$)", "/{id}", path2)
    path2 = re.sub(r"/[0-9a-fA-F]{16,}(?=/|$)", "/{id}", path2)
    if path2 == path:
        path2 = re.sub(r"/\d{4,}(?=/|$)", "/{id}", path2)
    q2 = ""
    id_query_keys = {"id", "vid", "video_id", "v", "play_id", "key", "code", "slug"}
    if query:
        parts = []
        for k, v in parse_qsl(query, keep_blank_values=True):
            if k.lower() in id_query_keys:
                parts.append(f"{k}={{id}}")
        q2 = "&".join(parts)
    if "{id}" in path2:
        # 路径里已经有 id 时，不把无关查询参数带进详情模板。
        q2 = ""
    if path2 == path and not q2:
        return ""
    tpl = path2 + (f"?{q2}" if q2 else "")
    if "{id}" not in tpl:
        return ""
    if tpl.count("{id}") > 2:
        return ""
    return tpl


def is_play_link(href: str) -> bool:
    if not href or href.startswith(("#", "javascript:", "mailto:", "data:")):
        return False
    if STATIC_EXT_RE.search(href):
        return False
    if re.search(
        r"/(?:search|login|register|tag|tags|category|categories|actress|actresses|maker|label|series)/|"
        r"[?&]page=",
        href,
        re.I,
    ):
        return False
    return bool(
        re.search(
            r"/(?:video|play|watch|vod|detail|movie|av|v)/[^/?#]+|"
            r"(?:[?&](?:id|vid|video_id|v)=[^&#]+)",
            href,
            re.I,
        )
    )


def extract_id_from_href(href: str) -> str:
    p = urlsplit(href)
    q = dict(parse_qsl(p.query))
    for k in ("id", "vid", "video_id", "v", "play_id"):
        if q.get(k):
            return q[k]
    m = re.search(r"/(?:video|play|watch|vod|detail|movie|av|v)/([^/?#]+)", p.path, re.I)
    if m:
        return m.group(1)
    return ""


def extract_embedded_json(text: str) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    for m in re.finditer(
        r"""<script[^>]+(?:id\s*=\s*["']__NEXT_DATA__["']|type\s*=\s*["']application/(?:ld\+)?json["'])[^>]*>(.*?)</script>""",
        text or "",
        re.I | re.S,
    ):
        raw = html_lib.unescape(m.group(1).strip())
        try:
            out.append(("embedded_json", json.loads(raw)))
        except Exception:
            continue
    return out


def find_list_of_dicts(data: Any) -> tuple[str, list[Any]]:
    best: tuple[float, int, str, list[Any]] | None = None

    def walk(node: Any, path: str, depth: int) -> None:
        nonlocal best
        if depth > 7:
            return
        if isinstance(node, list):
            dicts = [x for x in node[:50] if isinstance(x, dict)]
            if dicts:
                score = 0.0
                low = path.lower()
                for kw in ("list", "items", "videos", "results", "records", "rows", "data"):
                    if kw in low:
                        score += 5.0
                field_keys = {str(k).lower() for d in dicts[:8] for k in d.keys()}
                for pat in (
                    r"^(?:id|vid|video_?id|play_?id|code|bango)$",
                    r"title|name|subject",
                    r"cover|image|poster|thumb|pic",
                    r"date|release|publish",
                    r"actress|actor|cast|performer|star|model",
                    r"play|url|link|href|path",
                ):
                    if any(re.search(pat, k) for k in field_keys):
                        score += 0.75
                score += min(len(node), 200) / 200.0
                cand = (score, -depth, path, node)
                if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                    best = cand
            for i, x in enumerate(node[:12]):
                if isinstance(x, (dict, list)):
                    walk(x, f"{path}[{i}]", depth + 1)
        elif isinstance(node, dict):
            for k, v in list(node.items())[:100]:
                if isinstance(v, (dict, list)):
                    walk(v, f"{path}.{k}", depth + 1)

    walk(data, "$", 0)
    if best is None:
        return "", []
    return best[2], best[3]


def collect_pagination_meta(data: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    pat = re.compile(r"total|count|page|pages|limit|size|has_?more|offset|current", re.I)

    def walk(node: Any, path: str, depth: int) -> None:
        if depth > 5 or len(out) >= 24:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                sk = safe_field_key(k)
                if isinstance(v, (int, float, bool)) and pat.search(str(k)):
                    out[f"{path}.{sk}"] = v
                elif isinstance(v, str) and pat.search(str(k)) and v.strip().isdigit():
                    out[f"{path}.{sk}"] = int(v.strip())
                elif isinstance(v, (dict, list)):
                    walk(v, f"{path}.{sk}", depth + 1)
        elif isinstance(node, list):
            for i, x in enumerate(node[:2]):
                if isinstance(x, (dict, list)):
                    walk(x, f"{path}[{i}]", depth + 1)

    walk(data, "$", 0)
    # 只输出分页/总数相关字段；避免查询回显等字符串信息。
    return out


def placeholder(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return f"bool({str(value).lower()})"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return "str(empty)"
        if re.match(r"^[A-Za-z]{2,6}[-_]?\d{2,5}$", s):
            return "ABC-000"
        if re.match(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}", s):
            return "YYYY-MM-DDTHH:MM:SS"
        if re.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}", s):
            return "YYYY-MM-DD"
        if re.match(r"^https?://|^//", s):
            p = urlsplit("https:" + s if s.startswith("//") else s)
            ext = Path(p.path).suffix.lower()
            return f"url(host={p.hostname or '?'},ext={ext or '-'})"
        if re.match(r"^[\d\s\-+]+$", s):
            return f"str(digits,len={len(s)})"
        if re.match(r"^[0-9a-fA-F]{16,}$", s):
            return f"str(hex,len={len(s)})"
        return f"str(len={len(s)})"
    if isinstance(value, list):
        if not value:
            return "list[empty]"
        return f"list[{placeholder(value[0])}]"
    if isinstance(value, dict):
        keys = [safe_field_key(k) for k in list(value.keys())[:6]]
        more = "..." if len(value) > 6 else ""
        return f"dict(keys={','.join(keys)}{more})"
    return type(value).__name__


def placeholder_url(value: Any) -> str:
    if not isinstance(value, str):
        return placeholder(value)
    try:
        p = urlsplit(value)
    except ValueError:
        return "path(<invalid-url>)"
    path = mask_path_for_output(p.path or value)
    ext = Path(path).suffix.lower()
    qnames = [k for k, _ in parse_qsl(p.query, keep_blank_values=True)]
    out = path + (("?" + "&".join(f"{safe_field_key(k)}={{...}}" for k in qnames)) if qnames else "")
    return f"path({out},ext={ext or '-'})"


def iter_item_fields(item: dict[str, Any], prefix: str = "", depth: int = 0) -> Iterable[tuple[str, Any]]:
    """展开浅层嵌套对象，便于脱敏字段角色识别；不展开数组元素避免刷屏。"""
    for k, v in item.items():
        key = f"{prefix}{k}"
        yield key, v
        if isinstance(v, dict) and depth < 1:
            yield from iter_item_fields(v, key + ".", depth + 1)


def print_schema(data: Any, items: list[Any]) -> None:
    if isinstance(data, dict):
        top = []
        for k, v in list(data.items())[:30]:
            if not isinstance(v, (dict, list)) or k in {"data", "result", "results", "list", "items"}:
                top.append((k, placeholder(v)))
        if top:
            print("[response_fields]")
            print("| key | type | placeholder |")
            print("| --- | --- | --- |")
            for k, ph in top[:20]:
                print(f"| {safe_field_key(k)} | {type(data.get(k)).__name__} | {ph} |")
    keys: list[str] = []
    first_vals: dict[str, Any] = {}
    for item in items[:30]:
        if not isinstance(item, dict):
            continue
        for raw_key, v in iter_item_fields(item):
            sk = safe_field_key(raw_key)
            if sk not in first_vals:
                keys.append(sk)
                first_vals[sk] = v
    if not keys:
        print("[fields] 列表项不是对象，无法展开字段表")
        return
    print(f"[fields] item_count_sampled={min(len(items), 30)} keys={len(keys)}")
    print("| key | type | placeholder |")
    print("| --- | --- | --- |")
    for k in keys[:60]:
        v = first_vals.get(k)
        print(f"| {safe_field_key(k)} | {type(v).__name__} | {placeholder(v)} |")
    if len(keys) > 60:
        print(f"| ... | ... | 其余 {len(keys) - 60} 个键省略 |")


def print_json_summary(data: Any, label: str = "json") -> None:
    if isinstance(data, dict):
        print(f"[{label}] top_keys={[safe_field_key(k) for k in list(data.keys())[:20]]}")
    elif isinstance(data, list):
        print(f"[{label}] list_len={len(data)}")
    else:
        print(f"[{label}] type={type(data).__name__}")


def extract_target_from_item(item: dict[str, Any]) -> tuple[str, str, str, str]:
    detail_url = ""
    m3u8_url = ""
    item_id = ""
    item_code = ""
    id_keys = ["play_id", "playId", "video_id", "videoId", "vid", "id", "uuid", "slug", "key"]
    url_keys = [
        "play_url",
        "playUrl",
        "video_url",
        "videoUrl",
        "detail_url",
        "detailUrl",
        "watch_url",
        "watchUrl",
        "url",
        "link",
        "href",
        "path",
        "permalink",
    ]

    def candidate_dicts(root: dict[str, Any], depth: int = 0) -> Iterable[dict[str, Any]]:
        yield root
        if depth >= 2:
            return
        skip_key = re.compile(r"image|cover|poster|thumb|pic|gallery|actress|actor|tag|category", re.I)
        prefer_key = re.compile(r"video|play|data|item|info|detail|source|result", re.I)
        ordered = sorted(root.items(), key=lambda kv: (0 if prefer_key.search(str(kv[0])) else 1))
        for k, v in ordered:
            if skip_key.search(str(k)):
                continue
            if isinstance(v, dict):
                yield from candidate_dicts(v, depth + 1)
            elif isinstance(v, list) and v and isinstance(v[0], dict):
                yield from candidate_dicts(v[0], depth + 1)

    for d in candidate_dicts(item):
        if not detail_url and not m3u8_url:
            for k in url_keys:
                v = d.get(k)
                if not isinstance(v, str) or not v.strip():
                    continue
                low = v.strip().lower()
                if low.startswith(("javascript:", "#", "data:", "mailto:")):
                    continue
                if re.search(r"\.(?:jpe?g|png|webp|gif)(?:$|\?)", low):
                    continue
                if ".m3u8" in low:
                    m3u8_url = v.strip()
                else:
                    detail_url = v.strip()
                break
        if not item_id:
            for k in id_keys:
                v = d.get(k)
                if isinstance(v, (str, int)) and str(v).strip():
                    item_id = str(v).strip()
                    break
        if not item_code:
            for k, v in d.items():
                if not isinstance(v, str):
                    continue
                if re.search(r"code|bango|number|fanhao", str(k), re.I) and v.strip():
                    item_code = v.strip()
                    break
                if re.match(r"^[A-Za-z]{2,6}[-_]?\d{2,5}$", v.strip()):
                    item_code = v.strip()
                    break
        if detail_url or m3u8_url:
            if item_id and item_code:
                break
    if not item_id and item_code:
        item_id = item_code
    return detail_url, m3u8_url, item_id, item_code


def fill_id_placeholders(url: str, item_id: str) -> str:
    if not item_id:
        return url
    q = quote(str(item_id), safe="")
    for ph in ("${id}", "{id}", ":id", "%s"):
        url = url.replace(ph, q)
    url = url.replace("/undefined", "").replace("//?", "/?")
    return url


def extract_m3u8_urls(text: str, base_url: str) -> list[str]:
    t = normalize_escaped(text or "")
    pats = [
        re.compile(r"""https?://[^\s"'<>\\]+?\.m3u8(?:\?[^\s"'<>\\]*)?""", re.I),
        re.compile(r"""["'`]((?:https?:)?//[^"'`\s<>\\]+?\.m3u8(?:\?[^"'`\s<>\\]*)?)["'`]""", re.I),
        re.compile(r"""["'`](/[^"'`\s<>\\]+?\.m3u8(?:\?[^"'`\s<>\\]*)?)["'`]""", re.I),
        re.compile(r"""(?:src|href|data-src)=["']?([^"'\s>]+?\.m3u8(?:\?[^"'\s>]*)?)""", re.I),
    ]
    out: list[str] = []
    for pat in pats:
        for m in pat.finditer(t):
            raw = m.group(1) if m.lastindex else m.group(0)
            raw = raw.strip().rstrip("),;]")
            if not raw:
                continue
            out.append(join_url(base_url, raw))
    return list(dict.fromkeys(out))


def extract_m3u8_urls_from_json(data: Any, base_url: str) -> list[str]:
    out: list[str] = []

    def walk(node: Any, depth: int = 0) -> None:
        if depth > 8:
            return
        if isinstance(node, dict):
            for k, v in list(node.items())[:200]:
                if isinstance(v, str) and ".m3u8" in v:
                    out.append(join_url(base_url, normalize_escaped(v.strip())))
                elif isinstance(v, (dict, list)):
                    walk(v, depth + 1)
        elif isinstance(node, list):
            for x in node[:100]:
                if isinstance(x, str) and ".m3u8" in x:
                    out.append(join_url(base_url, normalize_escaped(x.strip())))
                elif isinstance(x, (dict, list)):
                    walk(x, depth + 1)

    walk(data)
    return list(dict.fromkeys(out))


def choose_m3u8(urls: list[str]) -> str:
    def score(u: str) -> tuple[int, int]:
        low = u.lower()
        s = 0
        for kw, w in (("master", 6), ("playlist", 4), ("index", 3), ("hls", 2), ("720", 3), ("m3u8", 1)):
            if kw in low:
                s += w
        return (-s, len(u))

    return sorted(urls, key=score)[0]


# ---------------------------------------------------------------------------
# m3u8 解析、加密检查、分片嗅探与解码
# ---------------------------------------------------------------------------


ATTR_RE = re.compile(r'([A-Za-z0-9-]+)=("[^"]*"|[^,]*)')


def parse_attr_list(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in ATTR_RE.finditer(raw or ""):
        k = m.group(1).upper()
        v = m.group(2).strip()
        if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
            v = v[1:-1]
        out[k] = v
    return out


def parse_m3u8(text: str, playlist_url: str) -> dict[str, Any]:
    lines = (text or "").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    result: dict[str, Any] = {
        "keys": [],
        "session_keys": [],
        "clear_key_tags": 0,
        "maps": [],
        "variants": [],
        "segments": [],
        "version": "",
        "target_duration": "",
        "media_sequence": "",
        "playlist_type": "",
        "endlist": False,
        "type": "media",
    }
    pending_variant: dict[str, str] | None = None
    pending_duration: float | None = None
    pending_byterange: str | None = None

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#EXT-X-KEY:"):
            attrs = parse_attr_list(line.split(":", 1)[1])
            req = {"tag": "EXT-X-KEY", **attrs}
            method = attrs.get("METHOD", "").upper()
            if method == "NONE":
                result["clear_key_tags"] += 1
            result["keys"].append(req)
        elif line.startswith("#EXT-X-SESSION-KEY:"):
            attrs = parse_attr_list(line.split(":", 1)[1])
            req = {"tag": "EXT-X-SESSION-KEY", **attrs}
            if attrs.get("METHOD", "").upper() == "NONE":
                result["clear_key_tags"] += 1
            result["session_keys"].append(req)
        elif line.startswith("#EXT-X-MAP:"):
            attrs = parse_attr_list(line.split(":", 1)[1])
            uri = attrs.get("URI", "")
            result["maps"].append(
                {
                    "tag": "EXT-X-MAP",
                    **attrs,
                    "url": join_url(playlist_url, uri) if uri else "",
                }
            )
        elif line.startswith("#EXT-X-STREAM-INF:"):
            pending_variant = parse_attr_list(line.split(":", 1)[1])
        elif line.startswith("#EXT-X-I-FRAME-STREAM-INF:"):
            # 不把 I-frame 列表当普通清晰度，避免误选。
            continue
        elif line.startswith("#EXT-X-MEDIA:"):
            continue
        elif line.startswith("#EXTINF:"):
            try:
                pending_duration = float(line.split(":", 1)[1].split(",", 1)[0])
            except Exception:
                pending_duration = None
        elif line.startswith("#EXT-X-BYTERANGE:"):
            pending_byterange = line.split(":", 1)[1].strip()
        elif line.startswith("#EXT-X-VERSION:"):
            result["version"] = line.split(":", 1)[1].strip()
        elif line.startswith("#EXT-X-TARGETDURATION:"):
            result["target_duration"] = line.split(":", 1)[1].strip()
        elif line.startswith("#EXT-X-MEDIA-SEQUENCE:"):
            result["media_sequence"] = line.split(":", 1)[1].strip()
        elif line.startswith("#EXT-X-PLAYLIST-TYPE:"):
            result["playlist_type"] = line.split(":", 1)[1].strip()
        elif line == "#EXT-X-ENDLIST":
            result["endlist"] = True
        elif line.startswith("#"):
            continue
        else:
            url = join_url(playlist_url, line)
            if pending_variant is not None:
                res = pending_variant.get("RESOLUTION", "")
                w = h = None
                m = re.match(r"(\d+)x(\d+)", res)
                if m:
                    w, h = int(m.group(1)), int(m.group(2))
                result["variants"].append(
                    {
                        **pending_variant,
                        "url": url,
                        "width": w,
                        "height": h,
                    }
                )
                pending_variant = None
            else:
                result["segments"].append(
                    {
                        "url": url,
                        "duration": pending_duration,
                        "byterange": pending_byterange,
                    }
                )
                pending_duration = None
                pending_byterange = None

    result["type"] = "master" if result["variants"] else "media"
    return result


def assert_unencrypted(parsed: dict[str, Any]) -> None:
    for key in parsed.get("keys", []) + parsed.get("session_keys", []):
        method = str(key.get("METHOD", "")).strip().upper()
        uri = str(key.get("URI", ""))
        if method == "NONE":
            continue
        if not method:
            method = "(missing)"
        if re.match(r"^(?:skd|data|widevine|fairplay|playready):", uri, re.I) or "SAMPLE-AES" in method or uri.startswith("skd://"):
            raise EncryptedHls(
                f"HLS 使用 DRM/加密：{key.get('tag')} METHOD={method} URI={sanitize_url(uri) if uri else '-'}",
                evidence=f"{key.get('tag')} METHOD={method}",
            )
        raise EncryptedHls(
            f"HLS 已加密：{key.get('tag')} METHOD={method} URI={sanitize_url(uri) if uri else '-'}",
            evidence=f"{key.get('tag')} METHOD={method}",
        )


def choose_variant(variants: list[dict[str, Any]], target_height: int) -> dict[str, Any] | None:
    if not variants:
        return None

    def key(v: dict[str, Any]) -> tuple[int, int]:
        h = v.get("height")
        try:
            bw = int(str(v.get("BANDWIDTH", "0")).replace(",", ""))
        except Exception:
            bw = 0
        if h:
            return (abs(int(h) - int(target_height)), -bw)
        return (9999, -bw)

    return min(variants, key=key)


def ext_from_url(url: str) -> str:
    try:
        return Path(urlsplit(url).path).suffix.lower()
    except Exception:
        return ""


def parse_byterange(raw: str) -> tuple[int, int] | None:
    m = re.match(r"^(\d+)(?:@(\d+))?$", (raw or "").strip())
    if not m:
        return None
    length = int(m.group(1))
    offset = int(m.group(2) or 0)
    return offset, offset + length - 1


def sniff_bytes(data: bytes, ext: str = "") -> dict[str, Any]:
    """独立于 URL 后缀的字节头嗅探。只分析前 512B，支持 TS/M2TS/fMP4/常见容器。"""
    head = data[:512]
    info: dict[str, Any] = {
        "format": "unknown",
        "head16_hex": head[:16].hex(),
        "head16_ascii": "".join(chr(b) if 32 <= b < 127 else "." for b in head[:16]),
        "first_box": "",
        "ts_sync": False,
        "ts_offset": -1,
        "ts_stride": 0,
        "ts_stride_188": False,
        "ts_m2ts": False,
        "ts_sync_hits": [],
        "disguised": False,
    }

    def find_sync(stride: int, need: int) -> list[int]:
        hits: list[int] = []
        if len(head) < stride * (need - 1) + 1:
            return hits
        max_off = min(stride - 1, len(head) - stride * (need - 1) - 1)
        for off in range(0, max(0, max_off) + 1):
            ok = True
            for k in range(need):
                if head[off + k * stride] != 0x47:
                    ok = False
                    break
            if ok:
                hits.append(off)
        return hits

    stride_used = 0
    sync_hits = find_sync(188, 3)
    if not sync_hits:
        sync_hits = find_sync(192, 3)
        if sync_hits:
            stride_used = 192
    else:
        stride_used = 188
    if not sync_hits:
        sync_hits = find_sync(188, 2)
        if sync_hits:
            stride_used = 188
    if not sync_hits:
        sync_hits = find_sync(192, 2)
        if sync_hits:
            stride_used = 192
    if not sync_hits and head[:1] == b"\x47":
        sync_hits = [0]
        stride_used = 188
    if sync_hits:
        info["ts_sync"] = True
        info["ts_offset"] = sync_hits[0]
        info["ts_stride"] = stride_used
        info["ts_stride_188"] = stride_used == 188
        info["ts_m2ts"] = stride_used == 192
        info["ts_sync_hits"] = sync_hits[:8]
        info["format"] = "mpegts"
    elif len(head) >= 8:
        box_type = head[4:8].decode("latin1", errors="ignore")
        box_size = int.from_bytes(head[:4], "big")
        if box_type in {"ftyp", "styp", "moov", "moof", "mdat", "sidx", "free", "skip", "prft", "emsg"}:
            info["format"] = "isobmff"
            info["first_box"] = box_type
            info["box_size"] = box_size
        elif head.startswith(b"FLV"):
            info["format"] = "flv"
        elif head.startswith(b"\x1aE\xdf\xa3"):
            info["format"] = "webm"
        elif head.startswith(b"\x89PNG\r\n\x1a\n"):
            info["format"] = "png"
        elif head.startswith(b"\xff\xd8\xff"):
            info["format"] = "jpeg"
        elif head.startswith(b"RIFF") and head[8:12] == b"WEBP":
            info["format"] = "webp"
        elif head.startswith(b"GIF8"):
            info["format"] = "gif"
    ext_map = {
        ".ts": "mpegts",
        ".m2ts": "mpegts",
        ".m4s": "isobmff",
        ".mp4": "isobmff",
        ".m4v": "isobmff",
        ".mov": "isobmff",
        ".jpg": "jpeg",
        ".jpeg": "jpeg",
        ".png": "png",
        ".webp": "webp",
        ".gif": "gif",
        ".flv": "flv",
        ".webm": "webm",
    }
    expected = ext_map.get((ext or "").lower(), "")
    info["expected_by_ext"] = expected
    info["disguised"] = bool(expected and info["format"] != expected)
    return info


def decode_tools_status() -> str:
    bits = [f"cv2={cv2.__version__}"]
    try:
        import decord  # type: ignore

        bits.append(f"decord={getattr(decord, '__version__', 'available')}")
    except Exception as exc:
        bits.append(f"decord=missing({type(exc).__name__})")
    try:
        import av  # type: ignore

        bits.append(f"av={getattr(av, '__version__', 'available')}")
    except Exception as exc:
        bits.append(f"av=missing({type(exc).__name__})")
    ffmpeg = shutil.which("ffmpeg")
    bits.append(f"ffmpeg={'yes' if ffmpeg else 'no'}")
    return " ".join(bits)


def decode_from_file(path: Path) -> dict[str, Any]:
    """优先 cv2，失败再 decord；不保存任何帧文件。"""
    errors: list[str] = []
    try:
        decoded = _decode_cv2(path)
        if decoded["frames"] > 0:
            return decoded
        errors.append("cv2: no frames")
    except Exception as exc:
        errors.append(f"cv2: {type(exc).__name__}: {redact_text(str(exc), 120)}")
    try:
        decoded = _decode_decord(path)
        if decoded["frames"] > 0:
            return decoded
        errors.append("decord: no frames")
    except Exception as exc:
        errors.append(f"decord: {type(exc).__name__}: {redact_text(str(exc), 120)}")
    raise ProbeFailure("解码失败：" + " | ".join(errors))


def _decode_cv2(path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return {
            "backend": "cv2",
            "frames": 0,
            "width": 0,
            "height": 0,
            "fps": 0.0,
            "fps_known": False,
            "duration": None,
            "truncated": False,
            "elapsed": 0.0,
        }
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    count = 0
    first_frame = None
    last_frame = None
    while count < MAX_DECODE_FRAMES:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if count == 0:
            first_frame = frame.copy()
        last_frame = frame
        count += 1
    cap.release()
    mid_frame = None
    mid_index = count // 2 if count else 0
    if count > 0:
        # 单独 seek 一次取中间帧，避免把整段所有帧都留在内存里。
        try:
            cap2 = cv2.VideoCapture(str(path))
            if cap2.isOpened():
                cap2.set(cv2.CAP_PROP_POS_FRAMES, int(mid_index))
                ok, frame = cap2.read()
                if ok and frame is not None:
                    mid_frame = frame
                cap2.release()
        except Exception:
            mid_frame = None
    if mid_frame is None:
        mid_frame = last_frame if last_frame is not None else first_frame
    if not width and first_frame is not None:
        height, width = first_frame.shape[:2]
    if not height and first_frame is not None:
        height, width = first_frame.shape[:2]
    fps_known = fps > 0
    truncated = count >= MAX_DECODE_FRAMES
    elapsed = time.perf_counter() - t0
    return {
        "backend": "cv2",
        "frames": count,
        "width": int(width),
        "height": int(height),
        "fps": float(fps) if fps_known else 0.0,
        "fps_known": fps_known,
        "duration": float(count / fps) if fps_known else None,
        "truncated": truncated,
        "elapsed": elapsed,
        "first_frame": first_frame,
        "mid_frame": mid_frame,
        "mid_index": mid_index,
    }


def _decode_decord(path: Path) -> dict[str, Any]:
    from decord import VideoReader, cpu  # type: ignore

    t0 = time.perf_counter()
    vr = VideoReader(str(path), ctx=cpu(0))
    total = len(vr)
    if total <= 0:
        return {
            "backend": "decord",
            "frames": 0,
            "width": 0,
            "height": 0,
            "fps": 0.0,
            "fps_known": False,
            "duration": None,
            "truncated": False,
            "elapsed": 0.0,
        }
    mid_index = total // 2
    rgb = vr[mid_index].asnumpy()
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    raw_fps = float(vr.get_avg_fps() or 0.0)
    fps_known = raw_fps > 0
    elapsed = time.perf_counter() - t0
    return {
        "backend": "decord",
        "frames": int(total),
        "width": int(frame.shape[1]),
        "height": int(frame.shape[0]),
        "fps": raw_fps if fps_known else 0.0,
        "fps_known": fps_known,
        "duration": float(total / raw_fps) if fps_known else None,
        "truncated": False,
        "elapsed": elapsed,
        "first_frame": frame,
        "mid_frame": frame,
        "mid_index": mid_index,
    }


def run_face_check(frame: Any) -> dict[str, Any]:
    """仅在内存中做人脸检出；只输出人数、置信度与 min_side/lap_var，不保存图像。"""
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    try:
        from p1_common import compute_face_metrics, load_face_app  # type: ignore
    except Exception as exc:
        raise ProbeFailure(f"人脸检出依赖不可用：{type(exc).__name__}: {redact_text(str(exc), 160)}") from exc
    try:
        app = load_face_app()
        faces = app.get(frame)
    except Exception as exc:
        raise ProbeFailure(f"人脸检出模型初始化/推理失败：{type(exc).__name__}: {redact_text(str(exc), 160)}") from exc
    faces = list(faces or [])
    metrics = []
    for face in faces:
        try:
            m = compute_face_metrics(frame, face)
        except Exception as exc:
            raise ProbeFailure(
                f"人脸指标计算失败：{type(exc).__name__}: {redact_text(str(exc), 160)}"
            ) from exc
        raw_score = getattr(face, "det_score", None)
        try:
            det_score = round(float(raw_score), 4) if raw_score is not None else 0.0
        except (TypeError, ValueError):
            det_score = 0.0
        metrics.append(
            {
                "det_score": det_score,
                "min_side": int(m.get("min_side", 0)),
                "lap_var": float(m.get("lap_var", 0.0)),
            }
        )
    print(f"[face] faces={len(metrics)}")
    for i, m in enumerate(metrics, 1):
        print(
            f"[face] #{i} det_score={m['det_score']} min_side={m['min_side']} "
            f"lap_var={m['lap_var']}"
        )
    return {"count": len(metrics), "faces": metrics}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="manko.fun 公开检索接口与无加密 HLS 最小验证（极低频、阅后即焚、遇门禁即停）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--base-url", default=DEFAULT_BASE, help="站点根地址")
    p.add_argument("--query", default=DEFAULT_QUERY, help="检索关键词/演员名/番号（默认用常见测试番号）")
    p.add_argument("--page", type=int, default=1, help="分页页码")
    hls_group = p.add_mutually_exclusive_group()
    hls_group.add_argument(
        "--probe-hls",
        dest="probe_hls",
        action="store_true",
        help="执行完整最小链路：搜索→详情→m3u8→1 个分片→嗅探/解码（默认开启）",
    )
    hls_group.add_argument("--no-probe-hls", dest="probe_hls", action="store_false", help="只验证首页与检索接口，不拉取 m3u8/分片")
    p.set_defaults(probe_hls=True)
    face_group = p.add_mutually_exclusive_group()
    face_group.add_argument("--check-face", dest="check_face", action="store_true", help="对抽样的单个解码帧做 SCRFD 人脸检出（不保存图像）")
    face_group.add_argument("--no-face-check", dest="check_face", action="store_false", help="关闭人脸检出（默认）")
    p.set_defaults(check_face=False)
    p.add_argument("--timeout", type=float, default=15.0, help="单次 HTTP 超时秒数")
    p.add_argument("--max-js", type=int, default=MAX_JS_FILES, help="最多读取的同源 JS bundle 数（硬上限 3）")
    p.add_argument("--max-segment-mb", type=float, default=MAX_SEGMENT_BYTES_DEFAULT_MB, help="单个抽样分片体积上限(MB，0.1~128)")
    p.add_argument("--variant-height", type=int, default=720, help="Master Playlist 优先选择的清晰度高度")
    p.add_argument(
        "--allow-player-api",
        action="store_true",
        help="详情页未直出 m3u8 时，允许额外请求 1 个播放信息 API（默认关闭以维持最小请求预算）",
    )
    p.add_argument("--query-param", default="q", help="检索关键词参数名（自动发现失败时兜底/显式 URL 使用）")
    p.add_argument("--page-param", default="page", help="分页参数名（自动发现失败时兜底/显式 URL 使用）")
    p.add_argument(
        "--search-url",
        default="",
        help="显式检索 URL（支持 {query}/{page} 占位符；不填则自动从表单/JS 发现）",
    )
    p.add_argument(
        "--detail-url-template",
        default="",
        help="显式详情 URL 模板（支持 {id}/{code} 占位符；不填则从首页/JS 发现）",
    )
    p.add_argument("--json", action="store_true", help="结束时输出脱敏后的 JSON 汇总")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.page < 1:
        print("[FATAL] --page 必须 >= 1", file=sys.stderr)
        return 3
    if args.timeout <= 0:
        print("[FATAL] --timeout 必须 > 0", file=sys.stderr)
        return 3
    if args.max_js < 0:
        print("[FATAL] --max-js 必须 >= 0", file=sys.stderr)
        return 3
    if args.max_js > MAX_JS_FILES:
        print(f"[warn] --max-js={args.max_js} 超过硬上限，已钳制为 {MAX_JS_FILES}")
        args.max_js = MAX_JS_FILES
    if not (0.1 <= args.max_segment_mb <= 128.0):
        print("[FATAL] --max-segment-mb 必须在 0.1~128 之间", file=sys.stderr)
        return 3
    if args.variant_height <= 0:
        print("[FATAL] --variant-height 必须 > 0", file=sys.stderr)
        return 3
    start = time.perf_counter()
    log = RequestLog()
    headers = {
        "User-Agent": USER_AGENT,
        "Accept-Language": "zh-CN,zh;q=0.9,ja;q=0.8,en;q=0.7",
    }
    limits = httpx.Limits(max_connections=4, max_keepalive_connections=2)
    exit_code = 0
    summary: dict[str, Any] = {}
    try:
        with httpx.Client(
            timeout=httpx.Timeout(args.timeout),
            follow_redirects=True,
            max_redirects=3,
            headers=headers,
            limits=limits,
        ) as client:
            probe = Probe(args, client, log)
            summary = probe.run()
            summary["ok"] = True
    except EncryptedHls as exc:
        exit_code = 2
        print(f"[BLOCKED] 加密 HLS，已停止：{redact_text(str(exc))}")
        if exc.evidence:
            print(f"[BLOCKED] evidence={redact_text(exc.evidence)}")
    except ProbeBlocked as exc:
        exit_code = 2
        print(f"[BLOCKED] 门禁/挑战/DRM，已停止：{redact_text(str(exc))}")
        if exc.status is not None:
            print(f"[BLOCKED] http_status={exc.status}")
        if exc.evidence:
            print(f"[BLOCKED] evidence={redact_text(exc.evidence)}")
    except ProbeFailure as exc:
        exit_code = 4
        print(f"[FAIL] {redact_text(str(exc))}")
    except KeyboardInterrupt:
        exit_code = 130
        print("[INTERRUPTED] 用户中断")
    except Exception as exc:
        exit_code = 4
        print(f"[ERROR] {type(exc).__name__}: {redact_text(str(exc))}")
    finally:
        elapsed = time.perf_counter() - start
        log.print_all()
        summary["exit_code"] = exit_code
        summary["request_count"] = len(log.records)
        summary["actual_http_requests"] = len(log.records) + sum(r.hops for r in log.records)
        summary["total_elapsed_s"] = round(elapsed, 3)
        print(
            f"[summary] exit_code={exit_code} logical_requests={len(log.records)} "
            f"actual_http_requests={summary['actual_http_requests']} elapsed={elapsed:.3f}s"
        )
        if args.json:
            print("[summary_json] " + json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

