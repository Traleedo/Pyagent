"""M10 acceptance tests: web_fetch / web_search (network-free via fakes)."""

import json
from unittest import mock

import pytest

from pyagent.tool import WebFetchTool, WebSearchTool, WorkspaceSandbox
from pyagent.tool import web as web_mod
from pyagent.tool.web import _assert_public_host, _parse_ddg_html, _strip_html


@pytest.fixture()
def tool(tmp_path):
    sandbox = WorkspaceSandbox(tmp_path)
    return WebFetchTool(sandbox), WebSearchTool(sandbox)


def _fake_urlopen(payload: bytes, content_type: str = "text/html; charset=utf-8"):
    """Build a context-manager stand-in for urllib.request.urlopen."""
    class _Resp:
        def __init__(self):
            self.headers = {"Content-Type": content_type}

        def read(self, n):
            return payload[:n]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    return lambda req, timeout: _Resp()


class TestHtmlExtraction:
    def test_script_and_style_dropped(self):
        html = "<html><head><style>body{color:red}</style><script>evil()</script></head>" \
               "<body><p>正文段落</p><div>第二行</div></body></html>"
        text = _strip_html(html)
        assert "正文段落" in text
        assert "第二行" in text
        assert "evil" not in text
        assert "color:red" not in text

    def test_whitespace_collapsed_lines_preserved(self):
        text = _strip_html("<p>a   b</p><p>c</p>")
        assert text == "a b\nc"

    def test_malformed_html_falls_back_to_tag_stripping(self):
        text = _strip_html("<p>unclosed <b>tags")
        assert "unclosed" in text
        assert "<" not in text


class TestSsrFGuard:
    def test_localhost_refused(self):
        with pytest.raises(Exception):
            _assert_public_host("localhost")

    @pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "::1"])
    def test_private_addresses_refused(self, ip):
        with mock.patch.object(web_mod.socket, "getaddrinfo", return_value=[(None, None, None, "", (ip, 0))]):
            with pytest.raises(web_mod._SSRFError):
                _assert_public_host("internal.example")

    def test_public_address_allowed(self):
        with mock.patch.object(web_mod.socket, "getaddrinfo", return_value=[(None, None, None, "", ("93.184.216.34", 0))]):
            _assert_public_host("example.com")  # must not raise


def _public_dns(*_args, **_kwargs):
    """Mock getaddrinfo (accepts the real host/port signature): tests run
    without network, DNS resolution is mocked by design."""
    return [(None, None, None, "", ("93.184.216.34", 0))]


class TestWebFetchTool:
    def test_html_reduced_to_text(self, tool):
        fetch, _ = tool
        payload = "<html><body><p>hello world</p></body></html>".encode("utf-8")
        with mock.patch.object(web_mod.socket, "getaddrinfo", _public_dns):
            with mock.patch.object(web_mod.urllib.request, "urlopen", _fake_urlopen(payload)):
                out = fetch.forward("https://example.com/page")
        assert "[web_fetch]" in out
        assert "hello world" in out

    def test_json_pretty_printed(self, tool):
        fetch, _ = tool
        payload = json.dumps({"key": "值"}).encode("utf-8")
        with mock.patch.object(web_mod.socket, "getaddrinfo", _public_dns):
            with mock.patch.object(web_mod.urllib.request, "urlopen",
                                   _fake_urlopen(payload, "application/json")):
                out = fetch.forward("https://api.example.com/data")
        assert '"key"' in out and "值" in out

    def test_private_blocked_even_without_dns(self, tool):
        fetch, _ = tool
        out = fetch.forward("http://localhost:8080/admin")
        assert "refused" in out

    def test_non_http_scheme_refused(self, tool):
        fetch, _ = tool
        assert "unsupported scheme" in fetch.forward("file:///etc/passwd")

    def test_network_error_returned_as_text(self, tool):
        fetch, _ = tool
        with mock.patch.object(web_mod.socket, "getaddrinfo", _public_dns):
            with mock.patch.object(web_mod.urllib.request, "urlopen",
                                   lambda req, timeout: (_ for _ in ()).throw(OSError("no route"))):
                out = fetch.forward("https://down.example.com")
        assert "failed" in out and "no route" in out

    def test_allow_private_opt_in(self, tool):
        fetch, _ = tool
        payload = b"<p>internal</p>"
        with mock.patch.object(web_mod.socket, "getaddrinfo", return_value=[(None, None, None, "", ("127.0.0.1", 0))]):
            with mock.patch.object(web_mod.urllib.request, "urlopen", _fake_urlopen(payload)):
                out = fetch.forward("http://127.0.0.1:8080/admin", allow_private=True)
        assert "internal" in out


class TestDdgParsing:
    def test_parses_titles_urls_snippets(self):
        html = """
        <div class="result">
        <a rel="nofollow" class="result__a" href="https://example.com/1">First <b>Result</b></a>
        <a class="result__snippet" href="#">first snippet text</a>
        </div>
        <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2F2">Second</a>
        <a class="result__snippet" href="#">second snippet</a>
        """
        rows = _parse_ddg_html(html, max_results=8)
        assert len(rows) == 2
        assert rows[0]["title"] == "First Result"
        assert rows[0]["url"] == "https://example.com/1"
        assert rows[0]["snippet"] == "first snippet text"
        assert rows[1]["url"] == "https://example.com/2"  # uddg redirect decoded

    def test_max_results_cap(self):
        html = "".join(
            f'<a class="result__a" href="https://e.com/{i}">t{i}</a>' for i in range(20))
        assert len(_parse_ddg_html(html, max_results=3)) == 3


class TestWebSearchTool:
    def test_tavily_backend_selected_by_env(self, tool, monkeypatch):
        _, search = tool
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
        seen = {}

        def fake_urlopen(req, timeout):
            seen["url"] = req.full_url
            seen["body"] = json.loads(req.data.decode("utf-8"))
            resp = mock.MagicMock()
            resp.read.return_value = json.dumps(
                {"results": [{"title": "T", "url": "https://x", "content": "c"}]}).encode("utf-8")
            resp.__enter__ = lambda s: resp
            resp.__exit__ = lambda s, *a: False
            return resp

        with mock.patch.object(web_mod.urllib.request, "urlopen", fake_urlopen):
            out = search.forward("pyagent framework")
        assert seen["url"] == "https://api.tavily.com/search"
        assert seen["body"]["api_key"] == "tvly-test"
        assert "backend: tavily" in out
        assert "T" in out

    def test_brave_backend_selected_by_env(self, tool, monkeypatch):
        _, search = tool
        monkeypatch.setenv("BRAVE_API_KEY", "brave-test")
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        seen = {}

        def fake_urlopen(req, timeout):
            seen["url"] = req.full_url
            seen["key"] = req.headers.get("X-subscription-key")
            resp = mock.MagicMock()
            resp.read.return_value = json.dumps(
                {"web": {"results": [{"title": "B", "url": "https://b", "description": "d"}]}}).encode("utf-8")
            resp.__enter__ = lambda s: resp
            resp.__exit__ = lambda s, *a: False
            return resp

        with mock.patch.object(web_mod.urllib.request, "urlopen", fake_urlopen):
            out = search.forward("test")
        assert "api.search.brave.com" in seen["url"]
        assert seen["key"] == "brave-test"
        assert "backend: brave" in out

    def test_ddg_fallback_without_keys(self, tool, monkeypatch):
        _, search = tool
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        monkeypatch.delenv("BRAVE_API_KEY", raising=False)
        ddg_html = ('<a class="result__a" href="https://example.com/a">Result A</a>'
                    '<a class="result__snippet" href="#">snip</a>').encode("utf-8")

        with mock.patch.object(web_mod.urllib.request, "urlopen", _fake_urlopen(ddg_html)):
            out = search.forward("anything")
        assert "duckduckgo" in out
        assert "Result A" in out

    def test_error_becomes_text_not_crash(self, tool, monkeypatch):
        _, search = tool
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        monkeypatch.delenv("BRAVE_API_KEY", raising=False)
        with mock.patch.object(web_mod.urllib.request, "urlopen",
                               lambda req, timeout: (_ for _ in ()).throw(OSError("offline"))):
            out = search.forward("q")
        assert "failed" in out

    def test_max_results_clamped(self, tool):
        _, search = tool
        # _select_backend returns (search_fn, label); the fake fn returns
        # (rows, label) — zero results path.
        with mock.patch.object(search, "_select_backend",
                               lambda: (lambda q, n: ([], "fake"), "fake")):
            out = search.forward("q", max_results=999)
        assert "no results" in out
