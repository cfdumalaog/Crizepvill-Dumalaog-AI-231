from voice_codex.web_search import WebSearch, format_search_response


class FakeResponse:
    def __init__(self, body: str) -> None:
        self.body = body.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit: int = -1) -> bytes:
        return self.body


def test_web_search_returns_safe_sources_and_caches(monkeypatch) -> None:
    calls = []
    html = """
    <a class="result__a" href="https://example.com/one">First result</a>
    <a class="result__snippet">A useful snippet.</a>
    <a class="result__a" href="javascript:alert(1)">Unsafe result</a>
    <a class="result__snippet">Should not be returned.</a>
    """

    def fake_urlopen(request, timeout):
        calls.append((request.full_url, timeout))
        return FakeResponse(html)

    monkeypatch.setattr("voice_codex.web_search.request.urlopen", fake_urlopen)
    search = WebSearch(ttl_s=60)
    first = search.search("agents", limit=3)
    second = search.search("agents", limit=3)

    assert first["ok"] is True
    assert first["results"] == [{"title": "First result", "url": "https://example.com/one", "snippet": "A useful snippet."}]
    assert second["cached"] is True
    assert len(calls) == 1
    assert "[First result](https://example.com/one)" in format_search_response(first)


def test_web_search_rejects_empty_or_unbounded_queries() -> None:
    search = WebSearch()
    for query in ("", "x" * 301):
        try:
            search.search(query)
        except ValueError as exc:
            assert "query" in str(exc)
        else:
            raise AssertionError("invalid query was accepted")

