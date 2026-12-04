"""Bounded public web search for DU-ME 4.

The search adapter deliberately keeps the provider small and replaceable. It
uses DuckDuckGo's public HTML result page, never accepts credentials, and
returns only safe HTTP(S) result links plus short snippets. A small in-memory
cache is the short-term memory for repeated web questions.
"""

from __future__ import annotations

import html
import base64
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib import parse, request


SEARCH_URL = "https://html.duckduckgo.com/html/"
FALLBACK_SEARCH_URL = "https://www.bing.com/search"
_USER_AGENT = "DU-ME-4-Web-Search/1.0"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_url(value: str) -> str | None:
    value = html.unescape(str(value or "")).strip()
    parsed = parse.urlparse(value)
    # Bing wraps destination links in a signed redirect. Decode only the
    # documented base64 ``u=a1...`` destination so citations remain readable.
    if parsed.netloc.lower().endswith("bing.com") and parsed.path.startswith("/ck/a"):
        encoded = parse.parse_qs(parsed.query).get("u", [""])[0]
        if encoded.startswith("a1"):
            try:
                decoded = base64.urlsafe_b64decode(encoded[2:] + "=" * (-len(encoded[2:]) % 4)).decode("utf-8")
                if decoded.startswith(("http://", "https://")):
                    value = decoded
                    parsed = parse.urlparse(value)
            except (ValueError, UnicodeDecodeError):
                pass
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None
    return value


@dataclass(frozen=True, slots=True)
class WebResult:
    title: str
    url: str
    snippet: str

    def as_dict(self) -> dict[str, str]:
        return {"title": self.title, "url": self.url, "snippet": self.snippet}


class _DuckParser(HTMLParser):
    """Parse only DuckDuckGo result anchors and snippets."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[WebResult] = []
        self._active: str | None = None
        self._buffer: list[str] = []
        self._current_url: str | None = None
        self._current_title = ""
        self._current_snippet = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes = set((dict(attrs).get("class") or "").split())
        if tag == "a" and "result__a" in classes:
            self._finish()
            self._active = "title"
            self._buffer = []
            self._current_url = _safe_url(dict(attrs).get("href") or "")
        elif tag in {"a", "div", "span"} and "result__snippet" in classes:
            self._active = "snippet"
            self._buffer = []

    def handle_endtag(self, tag: str) -> None:
        if self._active == "title" and tag == "a":
            self._current_title = " ".join("".join(self._buffer).split())
            self._active = None
        elif self._active == "snippet" and tag in {"a", "div", "span"}:
            self._current_snippet = " ".join("".join(self._buffer).split())
            self._active = None
            self._finish()

    def handle_data(self, data: str) -> None:
        if self._active:
            self._buffer.append(data)

    def _finish(self) -> None:
        if self._current_url and self._current_title:
            self.results.append(
                WebResult(
                    title=self._current_title[:240],
                    url=self._current_url,
                    snippet=self._current_snippet[:600],
                )
            )
        self._current_url = None
        self._current_title = ""
        self._current_snippet = ""


class _BingParser(HTMLParser):
    """Parse Bing's public HTML result cards when DuckDuckGo changes shape."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[WebResult] = []
        self._in_result = False
        self._title_active = False
        self._snippet_active = False
        self._buffer: list[str] = []
        self._current_url: str | None = None
        self._current_title = ""
        self._current_snippet = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())
        if tag == "li" and "b_algo" in classes:
            self._finish()
            self._in_result = True
            return
        if not self._in_result:
            return
        if tag == "a" and not self._current_url and self._current_title == "":
            self._current_url = _safe_url(attributes.get("href") or "")
            self._title_active = True
            self._buffer = []
        elif tag == "p" and self._current_title:
            self._snippet_active = True
            self._buffer = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._title_active:
            self._current_title = " ".join("".join(self._buffer).split())
            self._title_active = False
        elif tag == "p" and self._snippet_active:
            self._current_snippet = " ".join("".join(self._buffer).split())
            self._snippet_active = False
        elif tag == "li" and self._in_result:
            self._finish()

    def handle_data(self, data: str) -> None:
        if self._title_active or self._snippet_active:
            self._buffer.append(data)

    def _finish(self) -> None:
        if self._current_url and self._current_title:
            self.results.append(
                WebResult(
                    title=self._current_title[:240],
                    url=self._current_url,
                    snippet=self._current_snippet[:600],
                )
            )
        self._in_result = False
        self._title_active = False
        self._snippet_active = False
        self._buffer = []
        self._current_url = None
        self._current_title = ""
        self._current_snippet = ""


class WebSearch:
    """Thread-safe, bounded web search with a short-lived result cache."""

    def __init__(self, *, ttl_s: float = 300.0, max_entries: int = 64) -> None:
        self.ttl_s = max(0.0, float(ttl_s))
        self.max_entries = max(1, int(max_entries))
        self._cache: dict[str, tuple[float, dict]] = {}
        self._lock = threading.RLock()

    def search(self, query: str, *, limit: int = 5, timeout_s: float = 12.0) -> dict:
        value = " ".join(str(query or "").split()).strip()
        if not value or len(value) > 300:
            raise ValueError("web search query must contain 1-300 characters")
        limit = max(1, min(int(limit), 10))
        cache_key = f"{value.lower()}|{limit}"
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached and (time.monotonic() - cached[0]) <= self.ttl_s:
                response = dict(cached[1])
                response["cached"] = True
                return response

        results: list[WebResult] = []
        provider = "DuckDuckGo HTML"
        seen: set[str] = set()
        for search_url, parser_type, label in (
            (SEARCH_URL, _DuckParser, "DuckDuckGo HTML"),
            (FALLBACK_SEARCH_URL, _BingParser, "Bing HTML fallback"),
        ):
            url = search_url + "?" + parse.urlencode({"q": value})
            req = request.Request(
                url,
                headers={
                    "User-Agent": _USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml",
                    "Accept-Language": "en-US,en;q=0.9",
                },
            )
            try:
                with request.urlopen(req, timeout=float(timeout_s)) as response:
                    body = response.read(1_500_000).decode("utf-8", errors="replace")
            except OSError:
                continue
            parser = parser_type()
            parser.feed(body)
            for result in parser.results:
                if result.url in seen:
                    continue
                seen.add(result.url)
                results.append(result)
                if len(results) >= limit:
                    break
            if results:
                provider = label
                break
        payload = {
            "ok": True,
            "provider": provider,
            "query": value,
            "retrieved_at": _now(),
            "cached": False,
            "results": [result.as_dict() for result in results],
        }
        with self._lock:
            self._cache[cache_key] = (time.monotonic(), payload)
            while len(self._cache) > self.max_entries:
                self._cache.pop(next(iter(self._cache)))
        return payload


_DEFAULT_SEARCH = WebSearch()


def search_web(query: str, *, limit: int = 5, timeout_s: float = 12.0) -> dict:
    """Search the public web without exposing provider credentials."""

    try:
        return _DEFAULT_SEARCH.search(query, limit=limit, timeout_s=timeout_s)
    except Exception as exc:  # provider failures are safe task outcomes
        return {
            "ok": False,
            "error": "web_search_failed",
            "error_type": type(exc).__name__,
            "query": " ".join(str(query or "").split())[:300],
            "results": [],
        }


def format_search_response(payload: dict) -> str:
    """Create citation-rich Markdown suitable for the safe browser renderer."""

    if not payload.get("ok"):
        return "I could not complete a public web search right now."
    results = payload.get("results") or []
    if not results:
        return f"I found no public web results for **{payload.get('query', 'that query')}**."
    lines = [
        f"Public web results for **{payload.get('query', 'your query')}** "
        f"(retrieved {payload.get('retrieved_at', 'now')}):"
    ]
    for result in results:
        title = str(result.get("title") or "Untitled result").replace("[", "\\[").replace("]", "\\]")
        url = str(result.get("url") or "")
        snippet = " ".join(str(result.get("snippet") or "").split())
        lines.append(f"- [{title}]({url})" + (f" — {snippet}" if snippet else ""))
    return "\n".join(lines)

