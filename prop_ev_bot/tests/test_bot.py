import json
from decimal import Decimal as D

import httpx
import pandas as pd
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import main as cli
from src import config
from src.data.nba_loader import synthetic_logs
from src.execution import bot
from src.execution.notifier import Notifier
from src.kalshi.auth import Signer
from src.kalshi.client import KalshiClient
from src.models.blend import MarketBlend, Weight
from tests.conftest import run
from tests.test_client import FakeSleep

TEAMS = dict(zip(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"], ["ATL", "BOS", "CHI", "DAL", "DEN", "DET"]))
FAST = dict(n_estimators=25, n_jobs=1)
FULL = MarketBlend({"pts": Weight(0, 1, 1.0, 0.0, 1.0, 5000, 60)})          # a model that has earned full weight (test only)
NONE = MarketBlend()                                                        # a model that has earned nothing


def name(pid: str) -> str:
    return "Zed " + "".join(chr(97 + int(c)) for c in pid)


@pytest.fixture(scope="module")
def logs():
    d = synthetic_logs(n_players=60, n_games=60, seed=2)
    d["team"], d["opponent"] = d.team.map(TEAMS), d.opponent.map(TEAMS)
    d["player"] = d.player_id.map(name)
    d["name_key"] = d.player.str.lower()
    return d


class Kalshi:
    """A stand-in exchange: one game (ATL at BOS), points markets in a standard and a protected series."""
    def __init__(self, logs, yes_bid="0.03", yes_ask="0.05", size="500.00"):
        self.size = size
        self.day = logs.game_date.max() + pd.Timedelta(days=1)
        self.code = f"{self.day:%y}{self.day:%b}".upper() + f"{self.day:%d}ATLBOS"
        reg = logs[logs.team == "ATL"].groupby("player").agg(n=("pts", "size"), avg=("pts", "mean")).query("n >= 20").sort_values("avg")
        self.players = list(reg.index[-3:])
        self.yes_bid, self.yes_ask, self.calls, self.orders = yes_bid, yes_ask, [], []
        self.resting = [{"order_id": "old1", "client_order_id": "pev-abc", "created_time": "2020-01-01T00:00:00Z"},
                        {"order_id": "manual", "client_order_id": "typed-by-hand", "created_time": "2020-01-01T00:00:00Z"}]

    def market(self, series, who, i):
        return {"ticker": f"{series}-{self.code}-ATLX{i}-15", "event_ticker": f"{series}-{self.code}", "title": f"{who}: 15+ points", "status": "active",
                "floor_strike": 14.5, "yes_bid_dollars": self.yes_bid, "yes_ask_dollars": self.yes_ask, "no_bid_dollars": str(1 - D(self.yes_ask)),
                "no_ask_dollars": str(1 - D(self.yes_bid)), "volume_fp": "100.00", "yes_bid_size_fp": "500.00", "yes_ask_size_fp": "500.00"}

    def __call__(self, req: httpx.Request) -> httpx.Response:
        path, q = req.url.path.replace("/trade-api/v2", ""), req.url.params
        body = json.loads(req.content or b"{}")
        self.calls.append((req.method, path, body))
        if path == "/series":
            return httpx.Response(200, json={"series": [
                {"ticker": "KXNBAPTS", "title": "Pro Basketball Points", "fee_type": "quadratic", "fee_multiplier": 1},
                {"ticker": "KXNBAPTSPROT", "title": "Pro Basketball Points (Protected)", "fee_type": "quadratic", "fee_multiplier": 1},
                {"ticker": "KXNBAGAME", "title": "Pro Basketball Game", "fee_type": "quadratic", "fee_multiplier": 1}]})
        if path == "/markets":
            s = q.get("series_ticker")
            ms = [self.market(s, w, i) for i, w in enumerate(self.players)] if s in ("KXNBAPTS", "KXNBAPTSPROT") else []
            return httpx.Response(200, json={"markets": ms})
        if path == "/markets/orderbooks":
            return httpx.Response(200, json={"orderbooks": [{"ticker": t, "orderbook_fp": {
                "yes_dollars": [[self.yes_bid, self.size]], "no_dollars": [[str(1 - D(self.yes_ask)), self.size]]}} for t in q.get_list("tickers")]})
        if path == "/portfolio/balance":
            return httpx.Response(200, json={"balance_dollars": "1000.00"})
        if path == "/portfolio/positions":
            return httpx.Response(200, json={"market_positions": []})
        if path == "/portfolio/orders":
            return httpx.Response(200, json={"orders": self.resting})
        if req.method == "POST" and path == "/portfolio/events/orders":
            self.orders.append(body)
            return httpx.Response(201, json={"order": {"order_id": f"o{len(self.orders)}", "status": "executed"}})
        if req.method == "DELETE":
            return httpx.Response(200, json={})
        return httpx.Response(404, json={"error": {"code": "not_found", "message": path}})


def client(ex, signer=False, **over):
    sl = FakeSleep()
    s = config.Settings(**{"max_net_ev_pct": 1e9, **over})                 # the mock prices are far from the model on purpose
    return KalshiClient(s, Signer("k", Ed25519PrivateKey.generate()) if signer else None, transport=httpx.MockTransport(ex), sleep=sl, clock=lambda: sl.t), s


def kw(logs, ex, blend):
    return dict(logs=logs, injuries=pd.DataFrame(columns=["name_key", "player", "team", "status", "note"]), blend=blend, today=ex.day.date(),
                params=FAST, cache_models=False, verbose=False)


def test_scan_needs_no_key_and_keeps_standard_and_protected_apart(logs):
    ex = Kalshi(logs)
    c, s = client(ex)
    r = run(bot.scan("nba", s, client=c, **kw(logs, ex, FULL)))
    assert r["series"] == 2 and r["markets"] == 6 and r["games"] == 1 and r["priced"] == 6 and r["two_sided"] == 6
    assert all(m == "GET" for m, _, _ in ex.calls)                                           # read-only
    seen = r["opportunities"] + r["rejected"]
    assert {o["market"] for o in seen} == {"standard", "PROTECTED"}
    std = next(o for o in seen if o["market"] == "standard")
    assert std["ticker"].startswith("KXNBAPTS-") and all(o["ticker"].startswith("KXNBAPTSPROT-") for o in seen if o["market"] == "PROTECTED")
    best = r["opportunities"][0]
    assert best["side"] == "yes" and best["net_ev_pct"] > 3 and best["contracts"] >= 5 and best["p_used"] == best["p_model"]
    assert sum(o["stake"] for o in r["opportunities"]) <= 60 + 1e-6                          # the daily cap holds across the slate
    text = bot.render_scan(r)
    assert "+EV after fees" in text and "read-only" in text


def test_a_model_with_no_earned_weight_bets_nothing(logs):
    ex = Kalshi(logs)
    c, s = client(ex)
    r = run(bot.scan("nba", s, client=c, **kw(logs, ex, NONE)))
    assert r["opportunities"] == [] and len(r["rejected"]) == 6
    assert all(o["p_used"] == o["p_market"] and o["model_weight"] == 0 for o in r["rejected"])
    assert any("has not earned any weight" in n for n in r["notes"])
    assert "NO BET on this slate" in bot.render_scan(r)


def test_injured_players_are_blocked(logs):
    ex = Kalshi(logs)
    c, s = client(ex)
    k = kw(logs, ex, FULL)
    k["injuries"] = pd.DataFrame([dict(name_key=ex.players[-1].lower(), player=ex.players[-1], team="ATL", status="out", note="")])
    r = run(bot.scan("nba", s, client=c, **k))
    blocked = [o for o in r["rejected"] if o["player"] == ex.players[-1]]
    assert len(blocked) == 2 and all("listed out" in o["reasons"][0] for o in blocked)
    assert all(o["player"] != ex.players[-1] for o in r["opportunities"])


def test_paper_mode_writes_orders_to_a_file_and_sends_none(logs, tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "DATA", tmp_path)
    ex = Kalshi(logs)
    c, s = client(ex)                                                                        # defaults: demo, PAPER_MODE on, no key
    r = run(bot.trade("nba", s, client=c, **kw(logs, ex, FULL)))
    assert r["status"] == "ok" and r["orders"] and all(o["state"] == "paper" for o in r["orders"])
    assert ex.orders == [] and all(m == "GET" for m, _, _ in ex.calls)
    lines = (tmp_path / "orders_paper.jsonl").read_text().splitlines()
    assert len(lines) == len(r["orders"]) and json.loads(lines[0])["client_order_id"].startswith("pev-")


def test_demo_trading_reconciles_cancels_stale_orders_and_places_checked_orders(logs, tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "DATA", tmp_path)
    ex = Kalshi(logs, yes_bid="0.04", yes_ask="0.05", size="5000.00")                        # one-cent spread: taker orders
    c, s = client(ex, signer=True, paper_mode=False)
    note = Notifier(s)
    r = run(bot.trade("nba", s, client=c, notifier=note, **kw(logs, ex, FULL)))
    assert r["status"] == "ok" and r["cancelled"] == ["old1"]                                # the hand-typed order is left alone
    assert [x for x in ex.calls if x[0] == "DELETE"][0][1] == "/portfolio/events/orders/old1"
    assert ex.orders and len(ex.orders) == len([o for o in r["orders"] if o["state"] == "executed"])
    o = ex.orders[0]
    assert o["side"] == "bid" and o["price"] == "0.0500" and o["time_in_force"] == "immediate_or_cancel" and o["client_order_id"].startswith("pev-")
    assert float(o["count"]) >= 5 and float(o["count"]) * 0.05 <= 20.0
    assert note.sent and "net EV" in note.sent[0]
    assert (tmp_path / "orders_demo.jsonl").exists()


def test_thin_books_are_refused(logs):
    ex = Kalshi(logs, yes_bid="0.04", yes_ask="0.05", size="500.00")                         # $25 on offer, under the $50 minimum
    c, s = client(ex)
    r = run(bot.scan("nba", s, client=c, **kw(logs, ex, FULL)))
    assert r["opportunities"] == [] and all("offered near the best price" in o["reasons"][0] for o in r["rejected"])


def test_implausible_edges_and_wide_markets_are_not_bets(logs):
    ex = Kalshi(logs, yes_bid="0.04", yes_ask="0.05", size="5000.00")
    c, s = client(ex, max_net_ev_pct=25.0)                                                   # the shipped default
    r = run(bot.scan("nba", s, client=c, **kw(logs, ex, FULL)))
    assert r["opportunities"] == [] and all("implausibly large" in " ".join(o["reasons"]) for o in r["rejected"])
    wide = Kalshi(logs, yes_bid="0.01", yes_ask="0.65")
    c, s = client(wide)
    r = run(bot.scan("nba", s, client=c, **kw(logs, wide, FULL)))
    assert r["two_sided"] == 0 and r["opportunities"] == [] and r["rejected"] == []          # no usable price: not even evaluated


def test_resting_inside_the_spread_is_not_an_edge_when_the_model_has_no_weight(logs):
    ex = Kalshi(logs, yes_bid="0.03", yes_ask="0.09", size="5000.00")                        # a 6c market at a low price
    c, s = client(ex, max_net_ev_pct=25.0)
    r = run(bot.scan("nba", s, client=c, **kw(logs, ex, NONE)))
    assert r["two_sided"] == 6 and r["opportunities"] == []                                  # standard and protected alike


def test_prices_come_from_the_order_book_not_the_older_listing(logs):
    ex = Kalshi(logs, yes_bid="0.04", yes_ask="0.05", size="5000.00")
    listing = ex.market
    ex.market = lambda series, who, i: dict(listing(series, who, i), yes_bid_dollars="0.20", yes_ask_dollars="0.22")    # stale listing
    c, s = client(ex)
    r = run(bot.scan("nba", s, client=c, **kw(logs, ex, NONE)))
    assert r["rejected"] and all(o["yes_bid"] == 0.04 and o["yes_ask"] == 0.05 and o["p_market"] == 0.045 for o in r["rejected"])
    assert r["opportunities"] == []


def test_one_series_failing_does_not_lose_the_scan(logs):
    ex = Kalshi(logs)
    inner = ex.__call__

    def flaky(req):
        if req.url.path.endswith("/markets") and req.url.params.get("series_ticker") == "KXNBAPTSPROT":
            return httpx.Response(400, json={"error": {"code": "bad_request", "message": "nope"}})
        return inner(req)

    sl = FakeSleep()
    s = config.Settings()
    c = KalshiClient(s, None, transport=httpx.MockTransport(flaky), sleep=sl, clock=lambda: sl.t)
    r = run(bot.scan("nba", s, client=c, **kw(logs, ex, NONE)))
    assert r["markets"] == 3 and any("KXNBAPTSPROT" in n for n in r["notes"])


def test_no_key_means_no_orders(logs):
    ex = Kalshi(logs)
    c, s = client(ex, paper_mode=False)
    r = run(bot.trade("nba", s, client=c, **kw(logs, ex, FULL)))
    assert r["status"] == "no_key" and ex.calls == []


def test_production_needs_every_switch(logs, monkeypatch):
    ex = Kalshi(logs)
    c, s = client(ex, signer=True, env="prod", paper_mode=False, live_trading_enabled=True)
    r = run(bot.trade("nba", s, client=c, cli_env="prod", confirm_live=False, **kw(logs, ex, FULL)))
    assert r["status"] == "refused" and "--confirm-live" in r["reason"] and ex.calls == []
    c2, s2 = client(ex, signer=True, env="prod", paper_mode=False, live_trading_enabled=False)
    r2 = run(bot.trade("nba", s2, client=c2, cli_env="prod", confirm_live=True, **kw(logs, ex, FULL)))
    assert r2["status"] == "refused" and "LIVE_TRADING_ENABLED" in r2["reason"] and ex.calls == []
    for v in ("KALSHI_ENV", "LIVE_TRADING_ENABLED", "PAPER_MODE", "KALSHI_API_KEY_ID", "KALSHI_PRIVATE_KEY_PATH"):
        monkeypatch.delenv(v, raising=False)
    assert cli.main(["--sport", "nba", "--mode", "trade", "--env", "prod", "--confirm-live"]) == 2   # .env defaults: refused before any call
    assert cli.main(["--sport", "nba", "--mode", "trade", "--env", "prod"]) == 2


def test_notifier_posts_when_configured_and_never_raises():
    seen = []

    def handler(req):
        seen.append((str(req.url), json.loads(req.content)))
        return httpx.Response(204) if "discord" in str(req.url) else httpx.Response(500)

    n = Notifier(config.Settings(discord_webhook_url="https://discord.example/hook", telegram_bot_token="t", telegram_chat_id="1"),
                 transport=httpx.MockTransport(handler))
    assert run(n.send("hello")) is True and seen[0][1] == {"content": "hello"} and seen[1][1]["text"] == "hello"

    def boom(req):
        raise httpx.ConnectError("down")

    assert run(Notifier(config.Settings(discord_webhook_url="https://discord.example/hook"), transport=httpx.MockTransport(boom)).send("x")) is False
    assert run(Notifier(config.Settings()).send("quiet")) is False
