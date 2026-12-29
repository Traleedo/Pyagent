"""Web tools (M10): fetch a URL as readable text + pluggable web search.

Zero-dependency by design (stdlib urllib) so the core framework's install
footprint stays at jinja2/pyyaml/rich. Both tools share one fetch helper with
hard caps (timeout / size / output length) and an SSRF guard: private,
loopback and link-local hosts are refused unless the host explicitly opts in,
because the model supplies the URL and must not use the agent as a proxy
into the operator's LAN or cloud metadata endpoints.

Search backends, chosen per call so keys set at runtime are honored:
- ``TAVILY_API_KEY``  → Tavily REST API
- ``BRAVE_API_KEY``   → Brave Search REST API
- otherwise           → DuckDuckGo HTML endpoint (keyless; scraping — the
  fragile fallback, clearly labeled as such in tool output)
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import urllib.parse
import urllib.request
from html.parser import HTMLParser

from .filesystem import _WorkspaceTool  # shared constructor pattern (sandbox unused)

USER_AGENT = "pyagent-web/0.1 (agent tool; +https://github.com/local/pyagent)"
FETCH_TIMEOUT_S = 15.0
FETCH_MAX_BYTES = 1_000_000
FETCH_MAX_OUTPUT_CHARS = 6000
SEARCH_TIMEOUT_S = 12.0
SEARCH_MAX_RESULTS = 8

#: Hosts the SSRF guard always refuses, even before DNS.
_BLOCKED_HOSTS = {"localhost"}


# ---------------------------------------------------------------------------
# shared fetch plumbing
# ---------------------------------------------------------------------------

class _SSRFError(ValueError):
    """URL resolves to a private/loopback network."""


def _assert_public_host(host: str) -> None:
    """Refuse loopback / private / link-local targets (SSRF guard)."""
    if host.lower() in _BLOCKED_HOSTS:
        raise _SSRFError(f"refused host: {host} (private addresses are blocked)")
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as e:
        raise ValueError(f"cannot resolve host {host!r}: {e}") from e
    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr.split("%")[0])  # strip scope id (v6)
        except ValueError:
            continue
        if not ip.is_global:
            raise _SSRFError(
                f"refused: {host} resolves to a non-public address ({addr}); "
                "set allow_private=true to fetch inside the operator's network"
            )


def _http_get(url: str, *, timeout: float, max_bytes: int, extra_headers: dict[str, str] | None = None):
    """GET ``url``, return ``(payload_bytes, content_type)``; size-capped."""
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (guard: SSRF check upstream)
        payload = resp.read(max_bytes + 1)
        if len(payload) > max_bytes:
            payload = payload[:max_bytes]
        content_type = resp.headers.get("Content-Type", "")
        return payload, content_type


def fetch_url_text(
    url: str,
    *,
    timeout: float = FETCH_TIMEOUT_S,
    max_bytes: int = FETCH_MAX_BYTES,
    allow_private: bool = False,
) -> str:
    """Fetch a URL and return readable text (HTML → extracted body text)."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported scheme {parsed.scheme!r} (only http/https)")
    if not allow_private:
        # .hostname: lowercased, port and IPv6 brackets stripped
        _assert_public_host(parsed.hostname or "")

    payload, content_type = _http_get(url, timeout=timeout, max_bytes=max_bytes)
    mime = content_type.split(";")[0].strip().lower()

    if "html" in mime or mime in ("", "text/plain"):
        charset = "utf-8"
        if "charset=" in content_type:
            charset = content_type.split("charset=")[-1].strip("'\" ") or "utf-8"
        text = payload.decode(charset, errors="replace")
        return _strip_html(text) if "html" in mime else text.strip()
    if "json" in mime:
        try:
            return json.dumps(json.loads(payload.decode("utf-8", errors="replace")), ensure_ascii=False, indent=2)
        except ValueError:
            return payload.decode("utf-8", errors="replace")
    raise ValueError(f"unsupported content type {mime!r} — only text/html, text/plain and json are extracted")


class _TextExtractor(HTMLParser):
    """HTML → plain text: drops script/style/head chrome, newlines at block
    boundaries, collapses runs of whitespace."""

    _SKIP = {"script", "style", "noscript", "template", "svg", "head"}
    _BLOCK = {
        "p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article",
        "header", "footer", "nav", "h1", "h2", "h3", "h4", "h5", "h6",
        "pre", "blockquote", "hr", "form", "aside", "main",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._BLOCK:
            self._chunks.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in self._BLOCK:
            self._chunks.append("\n")

    def handle_data(self, data):
        if self._skip_depth == 0 and data.strip():
            self._chunks.append(data)

    def text(self) -> str:
        raw = "".join(self._chunks)
        lines = [re.sub(r"[ \t\r\f\v]+", " ", ln).strip() for ln in raw.split("\n")]
        return "\n".join(ln for ln in lines if ln)


def _strip_html(html_text: str) -> str:
    extractor = _TextExtractor()
    try:
        extractor.feed(html_text)
    except Exception:
        # Malformed markup: fall back to crude tag stripping rather than fail.
        no_tags = re.sub(r"<[^>]+>", " ", html_text)
        return re.sub(r"\s+", " ", no_tags).strip()
    return extractor.text()


def _bound_output(text: str, cap: int = FETCH_MAX_OUTPUT_CHARS) -> str:
    if len(text) <= cap:
        return text
    head = text[: cap // 2]
    tail = text[-cap // 4 :]
    omitted = len(text) - len(head) - len(tail)
    return f"{head}\n[... {omitted} characters omitted ...]\n{tail}"


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------

class WebFetchTool(_WorkspaceTool):
    name = "web_fetch"
    description = (
        "Fetches a public http(s) URL and returns readable text (HTML reduced "
        "to body text; JSON pretty-printed). Private/localhost addresses are "
        "blocked unless allow_private is set."
    )
    inputs = {
        "url": {"type": "string", "description": "The http(s) URL to fetch."},
        "allow_private": {
            "type": "boolean",
            "description": "Allow localhost/private-network addresses (operator opt-in).",
            "optional": True,
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(self, url: str, allow_private: bool = False) -> str:
        try:
            text = fetch_url_text(url, allow_private=allow_private)
        except _SSRFError as e:
            return f"[web_fetch] refused: {e}"
        except Exception as e:  # urllib raises a wide zoo; the model should see it as text
            return f"[web_fetch] failed: {type(e).__name__}: {e}"
        if not text.strip():
            return f"[web_fetch] fetched {url} but no extractable text was found."
        return _bound_output(f"[web_fetch] {url}\n\n{text}")


class WebSearchTool(_WorkspaceTool):
    """Pluggable search: Tavily/Brave when a key is configured, else DDG."""

    name = "web_search"
    description = (
        "Web search. Uses the Tavily or Brave API when TAVILY_API_KEY / "
        "BRAVE_API_KEY is configured; otherwise falls back to a keyless "
        "DuckDuckGo HTML query (best effort). Returns title/url/snippet rows."
    )
    inputs = {
        "query": {"type": "string", "description": "The search query."},
        "max_results": {
            "type": "integer",
            "description": f"Result cap (1-{SEARCH_MAX_RESULTS}). Default {SEARCH_MAX_RESULTS}.",
            "optional": True,
        },
    }
    output_type = "string"

    def forward(self, query: str, max_results: int = SEARCH_MAX_RESULTS) -> str:
        max_results = max(1, min(int(max_results), SEARCH_MAX_RESULTS))
        try:
            backend_fn, _ = self._select_backend()
            rows, label = backend_fn(query, max_results)
        except Exception as e:
            return f"[web_search] failed: {type(e).__name__}: {e}"
        if not rows:
            return f"[web_search] no results for {query!r} (backend: {label})."
        lines = [f"[web_search] backend: {label}"]
        for i, row in enumerate(rows, start=1):
            lines.append(f"{i}. {row['title']}\n   {row['url']}\n   {row['snippet']}")
        return "\n".join(lines)

    # -- backend selection (per call: runtime env changes are honored) ----

    def _select_backend(self):
        if os.environ.get("TAVILY_API_KEY"):
            return self._search_tavily, "tavily"
        if os.environ.get("BRAVE_API_KEY"):
            return self._search_brave, "brave"
        return self._search_ddg, "duckduckgo (keyless fallback)"

    def _search_tavily(self, query: str, max_results: int):
        body = json.dumps({
            "api_key": os.environ["TAVILY_API_KEY"],
            "query": query,
            "max_results": max_results,
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://api.tavily.com/search", data=body,
            headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
        )
        with urllib.request.urlopen(req, timeout=SEARCH_TIMEOUT_S) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        rows = [
            {"title": r.get("title") or "(untitled)", "url": r.get("url") or "",
             "snippet": (r.get("content") or "")[:300]}
            for r in data.get("results", [])[:max_results]
        ]
        return rows, "tavily"

    def _search_brave(self, query: str, max_results: int):
        url = ("https://api.search.brave.com/res/v1/web/search?q="
               + urllib.parse.quote(query) + f"&count={max_results}")
        req = urllib.request.Request(url, headers={
            "X-Subscription-Key": os.environ["BRAVE_API_KEY"],
            "Accept": "application/json", "User-Agent": USER_AGENT,
        })
        with urllib.request.urlopen(req, timeout=SEARCH_TIMEOUT_S) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        results = (data.get("web") or {}).get("results", [])[:max_results]
        rows = [
            {"title": r.get("title") or "(untitled)", "url": r.get("url") or "",
             "snippet": (r.get("description") or "")[:300]}
            for r in results
        ]
        return rows, "brave"

    def _search_ddg(self, query: str, max_results: int):
        url = ("https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(query)
               + f"&s={max_results}")
        payload, _ = _http_get(url, timeout=SEARCH_TIMEOUT_S, max_bytes=FETCH_MAX_BYTES)
        html_text = payload.decode("utf-8", errors="replace")
        return _parse_ddg_html(html_text, max_results), "duckduckgo (keyless fallback)"


def _parse_ddg_html(html_text: str, max_results: int) -> list[dict]:
    """Extract results from the DuckDuckGo HTML endpoint.

    Result anchors look like ``<a rel="nofollow" class="result__a" href="...">``
    with snippets in ``class="result__snippet"``; hrefs may be DDG redirects
    (``//duckduckgo.com/l/?uddg=<encoded>``) whose real target is the
    ``uddg`` parameter.
    """
    anchor_re = re.compile(
        r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )
    snippet_re = re.compile(
        r'<a[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )

    def _clean(fragment: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", fragment)).strip()

    anchors = anchor_re.findall(html_text)
    snippets = [_clean(s) for s in snippet_re.findall(html_text)]
    rows: list[dict] = []
    for i, (href, title_html) in enumerate(anchors[:max_results]):
        real_url = href
        if "uddg=" in href:
            parsed = urllib.parse.urlparse(href if href.startswith("http") else "https:" + href)
            real_url = urllib.parse.unquote(
                urllib.parse.parse_qs(parsed.query).get("uddg", [href])[0]
            )
        rows.append({
            "title": _clean(title_html) or "(untitled)",
            "url": real_url,
            "snippet": snippets[i] if i < len(snippets) else "",
        })
    return rows
