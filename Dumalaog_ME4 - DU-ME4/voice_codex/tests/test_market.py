import voice_codex.market as market
from voice_codex.market import normalize_symbol, parse_stockanalysis_quote, quote_response
from voice_codex.tasks import _market_symbol


def test_market_aliases_and_direct_prompt_detection() -> None:
    assert normalize_symbol("PSE:GCASH") == ("PSE:GCASH", "GCASH")
    assert _market_symbol("What is the recent stock price of GCash?") == "gcash"
    assert _market_symbol("What is the recent stock price of Ayala Corporation?") == "ayala corporation"
    assert _market_symbol("Give me a quick health check") is None
    assert _market_symbol("What is the unit price for Coca-Cola Can 330ml in the inventory workbook?") is None


def test_structured_quote_parser_returns_price_and_as_of() -> None:
    html = (
        'quote:{c:-.03,e:false,h:7.2,l:7.09,o:7.13,p:7.1,'
        'u:"At close: Dec 1, 2026",v:29843800,cl:7.13,'
        'cp:-.4207573632538604,ex:"Philippine Stock Exchange",'
        'ms:"closed",ts:1796083200000}'
    )
    result = parse_stockanalysis_quote(
        html, symbol="GCASH", source_url="https://example.invalid/GCASH"
    )
    assert result["ok"] is True
    assert result["price"] == 7.1
    assert result["previous_close"] == 7.13
    assert result["change"] == -0.03
    assert result["as_of"] == "At close: Dec 1, 2026"
    assert "7.10 PHP" in quote_response(result)


def test_market_query_resolves_company_name_without_alias_table(monkeypatch) -> None:
    lookup = 'results:[{s:"@pse/AC",n:"Ayala Corporation",t:"Stock",p:532.5,m:1}],noindex:true'
    quote = (
        'nameFull:"Ayala Corporation",quote:{c:-1.5,e:false,h:545,l:531,o:532.5,p:531,'
        'u:"At close: Dec 2, 2026",v:135430,cl:532.5,cp:-.2816901408,'
        'ex:"Philippine Stock Exchange",ms:"open",ts:1796169600000}'
    )
    monkeypatch.setattr(
        market,
        "_fetch_html",
        lambda url: lookup if "symbol-lookup" in url else quote,
    )
    result = market.get_stock_quote("Ayala Corporation")
    assert result["ok"] is True
    assert result["symbol"] == "AC"
    assert result["name"] == "Ayala Corporation"
    assert result["price"] == 531.0
    assert "lookup_url" in result
