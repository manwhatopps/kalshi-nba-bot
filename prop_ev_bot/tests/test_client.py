import json
from decimal import Decimal as D

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src import config
from src.kalshi import client as C
from src.kalshi.auth import Signer
from tests.conftest import run


class FakeSleep:
    """Virtual time: sleeping advances the clock the token buckets read, so tests never wait."""
    def __init__(self):
        self.calls, self.t = [], 0.0

    async def __call__(self, s):
        self.calls.append(s)
        self.t += s


def make(handler, settings=None, signer=None, **kw):
    sl = FakeSleep()
    c = C.KalshiClient(settings or config.Settings(), signer, transport=httpx.MockTransport(handler), sleep=sl, clock=lambda: sl.t, **kw)
    return c, sl


def test_fixed_point_strings_become_decimals_and_legacy_cents_are_ignored():
    m = C.parse_market({"ticker": "KXNBAPTS-26DEC01LACPHX-PHXDBOOKER1-25", "event_ticker": "KXNBAPTS-26DEC01LACPHX", "yes_bid_dollars": "0.4100",
                        "yes_ask_dollars": "0.4400", "no_bid_dollars": "0.5600", "no_ask_dollars": "0.5900", "yes_bid_size_fp": "12.50", "volume_fp": "1034.00",
                        "open_interest_fp": "88.00", "floor_strike": "24.5", "yes_bid": 99, "yes_ask": 1, "status": "active"})
    assert m.yes_bid == D("0.4100") and m.yes_ask == D("0.4400") and m.spread == D("0.0300")        # not the legacy 99 / 1
    assert m.yes_bid_size == D("12.50") and m.volume == D("1034.00") and m.floor_strike == D("24.5")
    assert m.series_ticker == "KXNBAPTS" and m.player_code == "PHXDBOOKER1" and m.game_code == "26DEC01LACPHX" and not m.protected
    assert C.dec("") is None and C.dec("abc") is None and C.dec(None, D("0")) == 0


def test_orderbook_asks_are_the_other_sides_bids():
    ob = C.parse_orderbook("T", {"orderbook_fp": {"yes_dollars": [["0.4000", "10.00"], ["0.4100", "5.00"]], "no_dollars": [["0.5500", "7.00"], ["0.5600", "3.00"]]}})
    assert ob.best_bid("yes") == D("0.4100") and ob.best_ask("yes") == D("0.4400")                  # 1 - best no bid
    assert ob.asks("yes") == [(D("0.4400"), D("3.00")), (D("0.4500"), D("7.00"))]
    assert ob.best_ask("no") == D("0.5900") and C.parse_orderbook("T", {}).best_ask("yes") is None


def test_protected_and_standard_player_markets_are_never_confused():
    std = C.classify_series("KXNBAREB", "NBA Player Rebounds")
    prot = C.classify_series("KXNBAREBPROT", "NBA Player Rebounds Protected", "quadratic", "1")
    assert std.stat == prot.stat == "rebounds" and not std.protected and prot.protected
    assert std.twin == "KXNBAREBPROT" and prot.twin == "KXNBAREB"
    assert C.classify_series("KXNFLRECYDSPROT", "Receiving Yards Protected").protected
    assert C.classify_series("KXNBAREB", "NBA Player Rebounds Protected").protected                 # a title that says protected wins
    assert C.classify_series("KXNBAGAME", "NBA game") is None and C.classify_series("KXMLBHR", "x") is None


def test_token_bucket_waits_exactly_as_long_as_the_refill_needs():
    async def go():
        t = [0.0]
        waits = []

        async def sleep(s):
            waits.append(s)
            t[0] += s
        b = C.TokenBucket(10.0, 20.0, clock=lambda: t[0], sleep=sleep)
        assert await b.acquire(20) == 0.0                              # a full bucket pays at once
        w = await b.acquire(10)                                        # empty: 10 tokens at 10 a second is one second
        return w, waits
    w, waits = run(go())
    assert w == pytest.approx(1.0) and waits == [pytest.approx(1.0)]


def test_429_is_retried_with_growing_backoff_and_the_cost_header_is_learned():
    seen = []

    def handler(req: httpx.Request):
        seen.append(req.url.path)
        if len(seen) <= 2:
            return httpx.Response(429, json={"error": {"code": "too_many_requests", "message": "too many requests"}},
                                  headers={"X-RateLimit-Cost": "50", "X-RateLimit-Remaining": "5", "X-RateLimit-Limit": "600"})
        return httpx.Response(200, json={"markets": [], "cursor": ""}, headers={"X-RateLimit-Cost": "50"})

    async def go():
        c, sl = make(handler)
        out = await c.markets("KXNBAPTS")
        await c.aclose()
        return c, sl, out
    c, sl, out = run(go())
    assert out == [] and len(seen) == 3 and c.stats["rate_limited"] == 2
    backoffs = [s for s in sl.calls if s > 0]
    assert len(backoffs) >= 2 and max(backoffs) >= 0.5 and len(backoffs) < 12                       # there is no Retry-After to lean on
    assert c.costs["/markets"] == 50.0


def test_requests_are_signed_only_when_a_key_is_present_and_the_query_is_not_signed():
    got = {}

    def handler(req: httpx.Request):
        got["headers"], got["url"] = dict(req.headers), str(req.url)
        return httpx.Response(200, json={"series": {"ticker": "KXNBAPTS", "fee_type": "quadratic", "fee_multiplier": "1"}})

    async def go(signer):
        c, _ = make(handler, signer=signer)
        await c.series("KXNBAPTS")
        await c.aclose()
    run(go(None))
    assert "kalshi-access-signature" not in got["headers"]
    key = Ed25519PrivateKey.generate()
    run(go(Signer("kid", key)))
    assert got["headers"]["kalshi-access-key"] == "kid" and "kalshi-access-signature" in got["headers"]


def test_orders_are_refused_in_paper_mode_and_on_production_without_explicit_permission():
    sent = []

    def handler(req: httpx.Request):
        sent.append(req.url.path)
        return httpx.Response(201, json={"order": {"order_id": "abc"}})
    signer = Signer("kid", Ed25519PrivateKey.generate())

    async def place(settings, **kw):
        c, _ = make(handler, settings, signer, **kw)
        try:
            return await c.create_order("KXNBAPTS-X-Y-25", "no", 10, "0.60")
        finally:
            await c.aclose()
    with pytest.raises(C.SafetyError):
        run(place(config.Settings(paper_mode=True)))
    with pytest.raises(C.SafetyError):
        run(place(config.Settings(env="prod", paper_mode=False, live_trading_enabled=True)))        # the client itself must be told
    assert sent == []
    assert run(place(config.Settings(env="demo", paper_mode=False)))["order"]["order_id"] == "abc"
    assert sent == ["/trade-api/v2/portfolio/events/orders"]


def test_buying_no_is_an_ask_on_the_yes_book_at_one_minus_the_price():
    b = C.KalshiClient.order_body("T", "no", 10, "0.60", post_only=True)
    assert b["side"] == "ask" and b["price"] == "0.4000" and b["count"] == "10.00" and b["post_only"] is True
    y = C.KalshiClient.order_body("T", "yes", "2.5", "0.41", time_in_force="immediate_or_cancel")
    assert y["side"] == "bid" and y["price"] == "0.4100" and y["time_in_force"] == "immediate_or_cancel"
    for bad in (dict(outcome="maybe"), dict(price="1.00"), dict(contracts=0), dict(time_in_force="GTT")):
        args = dict(ticker="T", outcome="yes", contracts=1, price="0.5") | bad
        with pytest.raises(ValueError):
            C.KalshiClient.order_body(args.pop("ticker"), args.pop("outcome"), args.pop("contracts"), args.pop("price"), **args)


def test_production_needs_four_separate_switches():
    ok = config.Settings(env="prod", live_trading_enabled=True, paper_mode=False)
    assert config.live_orders_allowed(ok, "prod", True)[0]
    assert not config.live_orders_allowed(ok, "prod", False)[0]
    assert not config.live_orders_allowed(ok, "demo", True)[0]
    assert not config.live_orders_allowed(config.Settings(env="prod", live_trading_enabled=False, paper_mode=False), "prod", True)[0]
    assert not config.live_orders_allowed(config.Settings(env="prod", live_trading_enabled=True, paper_mode=True), "prod", True)[0]
    d = config.Settings()
    assert d.env == "demo" and d.paper_mode and not d.live_trading_enabled                          # the defaults are the safe ones
