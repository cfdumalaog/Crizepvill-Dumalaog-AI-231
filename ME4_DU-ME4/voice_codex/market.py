"""Bounded public-market lookup used by ME4 for current quote questions.

The lookup accepts only a small, explicit set of PSE symbols and parses the
structured quote object embedded in the public StockAnalysis page. It does not
execute page JavaScript, submit credentials, or treat arbitrary page text as a
price. Quotes are delayed or last-close data and are always returned with the
source URL and the provider's as-of label.
"""

from __future__ import annotations

import re
from datetime import datetime
from html import unescape
from urllib import parse, request


_USER_AGENT = "DU-ME-4-Voice-Agent/1.0"
_HEADERS = {
    "User-Agent": _USER_AGENT,
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://stockanalysis.com/",
}
_SYMBOL_RE = re.compile(r"[A-Za-z0-9_.:-]+")
_LOOKUP_RESULT_RE = re.compile(
    r's:"@pse/(?P<symbol>[A-Z][A-Z0-9.]{1,9})",'
    r'n:"(?P<name>[^"]+)",t:"(?P<kind>[^"]+)"'
)


def normalize_symbol(symbol: str) -> tuple[str, str]:
    """Return an exchange-qualified PSE symbol and its page symbol."""

    raw = " ".join(str(symbol or "").split()).strip().upper()
    if not raw or len(raw) > 24 or not _SYMBOL_RE.fullmatch(raw):
        raise ValueError("invalid_stock_symbol")
    parts = raw.split(":", 1)
    exchange, base = (parts[0], parts[1]) if len(parts) == 2 else ("PSE", parts[0])
    if exchange not in {"PSE", "PS"}:
        raise ValueError("only_pse_symbols_are_supported")
    if not re.fullmatch(r"[A-Z][A-Z0-9.]{1,9}", base):
        raise ValueError("invalid_stock_symbol")
    return f"PSE:{base}", base


def _fetch_html(url: str, *, timeout: float = 12.0) -> str:
    response = request.urlopen(request.Request(url, headers=_HEADERS), timeout=timeout)
    return response.read().decode("utf-8", errors="replace")


def resolve_pse_symbol(query: str) -> dict:
    """Resolve a company name or ticker through the live public lookup page."""

    value = " ".join(str(query or "").split()).strip()
    if not value or len(value) > 80:
        return {"ok": False, "error": "invalid_market_query", "query": value}
    lookup_url = "https://stockanalysis.com/symbol-lookup/?q=" + parse.quote(value)
    try:
        html = _fetch_html(lookup_url)
    except Exception as exc:  # noqa: BLE001 - convert provider failure to UI data
        return {
            "ok": False,
            "error": "market_symbol_lookup_failed",
            "error_type": type(exc).__name__,
            "query": value,
            "lookup_url": lookup_url,
        }
    for match in _LOOKUP_RESULT_RE.finditer(html):
        if match.group("kind").lower() != "stock":
            continue
        qualified, base = normalize_symbol(f"PSE:{match.group('symbol')}")
        return {
            "ok": True,
            "query": value,
            "qualified_symbol": qualified,
            "symbol": base,
            "name": unescape(match.group("name")),
            "lookup_url": lookup_url,
        }
    return {"ok": False, "error": "pse_symbol_not_found", "query": value, "lookup_url": lookup_url}


def _quote_number(quote: str, key: str) -> float | None:
    match = re.search(rf"(?:^|,)\s*{re.escape(key)}:(-?(?:\d+(?:\.\d+)?|\.\d+))", quote)
    return float(match.group(1)) if match else None


def _quote_text(quote: str, key: str) -> str:
    match = re.search(rf"(?:^|,)\s*{re.escape(key)}:\"([^\"]*)\"", quote)
    return unescape(match.group(1)).strip() if match else ""


def _page_company_name(html: str, symbol: str) -> str:
    for pattern in (
        r'nameFull:"([^\"]+)"',
        r'"legalName":"([^\"]+)"',
        r'<h1[^>]*>\s*([^<(]+)\s*\(PSE:' + re.escape(symbol) + r'\)',
    ):
        match = re.search(pattern, html or "", re.I)
        if match:
            return unescape(match.group(1)).strip()
    return symbol


def parse_stockanalysis_quote(html: str, *, symbol: str, source_url: str, name: str | None = None) -> dict:
    """Parse StockAnalysis' compact structured quote object."""

    match = re.search(r"quote:\{([^{}]+)\}", html or "")
    if not match:
        return {"ok": False, "error": "structured_quote_not_found", "symbol": symbol}
    quote = match.group(1)
    price = _quote_number(quote, "p")
    if price is None:
        return {"ok": False, "error": "quote_price_not_found", "symbol": symbol}
    timestamp_ms = _quote_number(quote, "ts")
    as_of = _quote_text(quote, "u")
    if not as_of and timestamp_ms:
        as_of = datetime.fromtimestamp(int(timestamp_ms / 1000)).astimezone().isoformat()
    previous = _quote_number(quote, "cl")
    change = _quote_number(quote, "c")
    change_percent = _quote_number(quote, "cp")
    volume = _quote_number(quote, "v")
    return {
        "ok": True,
        "symbol": symbol,
        "name": name or _page_company_name(html, symbol),
        "price": price,
        "currency": "PHP",
        "exchange": _quote_text(quote, "ex") or "Philippine Stock Exchange",
        "market_state": _quote_text(quote, "ms"),
        "previous_close": previous,
        "change": change,
        "change_percent": change_percent,
        "volume": int(volume) if volume is not None else None,
        "as_of": as_of,
        "source_url": source_url,
        "delayed": True,
    }


def get_stock_quote(symbol: str) -> dict:
    """Fetch a bounded delayed/last-close quote for a PSE symbol."""
    raw = " ".join(str(symbol or "").split()).strip()
    if re.fullmatch(r"(?:PSE|PS):[A-Za-z][A-Za-z0-9.]{1,9}", raw, re.I):
        qualified, base = normalize_symbol(raw)
        resolved = {"ok": True, "qualified_symbol": qualified, "symbol": base, "query": raw}
    else:
        resolved = resolve_pse_symbol(raw)
        if not resolved.get("ok"):
            return resolved
        qualified, base = resolved["qualified_symbol"], resolved["symbol"]
    source_url = f"https://stockanalysis.com/quote/pse/{base}/"
    try:
        html = _fetch_html(source_url)
    except Exception as exc:  # noqa: BLE001 - keep provider failures bounded
        return {
            "ok": False,
            "error": "stock_quote_request_failed",
            "error_type": type(exc).__name__,
            "symbol": base,
            "query": raw,
            "source_url": source_url,
            "lookup_url": resolved.get("lookup_url"),
        }
    result = parse_stockanalysis_quote(
        html, symbol=base, source_url=source_url, name=resolved.get("name")
    )
    result.update(
        qualified_symbol=qualified,
        query=raw,
        lookup_url=resolved.get("lookup_url"),
    )
    return result


def quote_response(quote: dict) -> str:
    """Format a concise, spoken-safe answer from a verified quote object."""

    if not quote.get("ok"):
        query = quote.get("query") or quote.get("symbol") or "that company"
        return f"I could not retrieve a verified public-market quote for {query} right now."
    price = quote["price"]
    change = quote.get("change")
    change_percent = quote.get("change_percent")
    movement = ""
    if isinstance(change, (int, float)) and isinstance(change_percent, (int, float)):
        movement = f" Change: {change:+.2f} PHP ({change_percent:+.2f}%)."
    as_of = quote.get("as_of") or "the latest available session"
    return (
        f"{quote.get('name', quote['symbol'])} ({quote['symbol']}) is {price:.2f} PHP per share."
        f"{movement} The quote is delayed or last-close data, as of {as_of}."
    )
