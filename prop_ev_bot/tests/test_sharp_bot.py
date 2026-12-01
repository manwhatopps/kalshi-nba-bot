"""The sharp-consensus scan, the stale-quote cancellation and the maker-first trading loop, against a mocked exchange."""
import datetime as dt
import json

import pytest

import main as cli
from src import config
from src.execution import bot
from src.execution.notifier import Notifier
from src.models.correlation import CorrelationModel, Leg
from src.signals import sharp_consensus as S
from src.strategy import combo_builder as CB
from src.strategy import ev_engine as E
from tests.conftest import run
from tests.test_bot import Kalshi, client, logs  # noqa: F401  (logs is a fixture)

BOOKS = ("pinnacle", "draftkings", "fanduel", "betmgm")
NO_INJ = __import__("pandas").DataFrame(columns=["name_key", "status"])


def quotes(ex, over=-150, under=125, point=14.5, books=BOOKS, players=None, hours=6.0, now=1_800_000_000.0):
    """Every book quotes the same pair on each of the mock exchange's players."""
    return [S.Quote(b, "nba", ex.day.date(), "ATL", "BOS", p, S.player_key(p), "pts", point, over, under, now + hours * 3600)
            for b in books for p in (players or ex.players)]


def test_consensus_uncertainty_is_shaved_off_the_side_being_bought(logs):
    ex = Kalshi(logs, yes_bid="0.50", yes_ask="0.54", size="5000.00")
    mixed = quotes(ex, over=-150, under=125, books=BOOKS[:2]) + quotes(ex, over=-140, under=116, books=BOOKS[2:])   # books differ a little
    f = next(iter(S.consensus(mixed).values()))
    assert f.ok and f.se == pytest.approx(f.std / 2) and f.se > 0.003
    c, s = client(ex)
    r = run(bot.scan_sharp("nba", s, client=c, quotes=mixed, **kw(ex)))
    assert r["rows"][0]["p_side"] == pytest.approx(f.p_yes - f.se, abs=1e-4) and r["rows"][0]["fair"] == pytest.approx(f.p_yes, abs=1e-4)
    c, s = client(ex, consensus_se_shade=0.0)
    r = run(bot.scan_sharp("nba", s, client=c, quotes=mixed, **kw(ex)))
    assert r["rows"][0]["p_side"] == pytest.approx(f.p_yes, abs=1e-4)


def kw(ex, **over):
    return {**dict(injuries=NO_INJ, corr=False, today=ex.day.date(), now=1_800_000_000.0, verbose=False), **over}


def fair_of(over=-150, under=125):
    return S.devig(S.american_to_prob(over), S.american_to_prob(under), "power")[0]


# ---------------------------------------------------------------- scan
def test_scan_prices_standard_markets_from_the_books_and_skips_protected(logs):
    ex = Kalshi(logs, yes_bid="0.50", yes_ask="0.54", size="5000.00")
    c, s = client(ex)
    r = run(bot.scan_sharp("nba", s, client=c, quotes=quotes(ex), **kw(ex)))
    assert r["source"] == "provided" and r["markets"] == 6 and r["matched"] == 3 and len(r["rows"]) == 3
    assert all(o["market"] == "standard" and o["ticker"].startswith("KXNBAPTS-") for o in r["rows"])
    assert r["unmatched"] == {"protected market (compared only with --allow-protected)": 3}
    assert all(m == "GET" for m, _, _ in ex.calls)                                           # read-only
    o = r["rows"][0]
    p = fair_of()
    assert o["books"] == 4 and o["fair"] == pytest.approx(p, abs=1e-4) and (o["yes_bid"], o["yes_ask"]) == (0.50, 0.54)
    assert o["action"] == "MAKER YES @ 53c" and o["route"] == "maker"                        # fair 58.7c: capped one cent under the ask
    assert o["net_ev_pct"] == pytest.approx((p - 0.53) / 0.53 * 100, abs=0.02)               # edge = fair - bid, nothing from the spread
    text = bot.render_sharp(r)
    for col in ("Ticker", "Player & Stat", "Books", "Sharp Fair", "Kalshi Bid/Ask", "Best Action", "Net EV%", "Suggested Stake"):
        assert col in text
    assert "MAKER YES @ 53c" in text and "50c /  54c" in text


def test_protected_markets_need_the_flag_and_get_the_haircut(logs):
    ex = Kalshi(logs, yes_bid="0.50", yes_ask="0.54", size="5000.00")
    c, s = client(ex)
    r = run(bot.scan_sharp("nba", s, client=c, quotes=quotes(ex), allow_protected=True, **kw(ex)))
    prot = [o for o in r["rows"] if o["market"] == "PROTECTED"]
    std = [o for o in r["rows"] if o["market"] == "standard"]
    assert len(prot) == 3 and len(std) == 3 and all(o["ticker"].startswith("KXNBAPTSPROT-") for o in prot)
    p = fair_of()
    side = [o for o in prot if o["side"] == "yes" and o.get("p_side")]
    assert side and all(o["p_side"] == pytest.approx(p + 0.02 * (1 - p) * 0.54 - 0.01, abs=1e-3) for o in side)
    assert all(o["p_side"] == pytest.approx(p, abs=1e-4) for o in std if o["side"] == "yes")
    assert "[P]" in bot.render_sharp(r)


def test_a_neighbouring_line_is_never_used(logs):
    ex = Kalshi(logs, yes_bid="0.50", yes_ask="0.54")
    c, s = client(ex)
    r = run(bot.scan_sharp("nba", s, client=c, quotes=quotes(ex, point=15.5), **kw(ex)))      # books at 15.5, Kalshi asks 15+ (= 14.5)
    assert r["matched"] == 0 and r["rows"] == [] and r["opportunities"] == []
    assert r["unmatched"]["no sportsbook line at exactly this threshold (never matched to a neighbouring line)"] == 3
    assert "NO BET on this slate" in bot.render_sharp(r)
    r = run(bot.scan_sharp("nba", s, client=client(ex)[0], quotes=quotes(ex, point=15.0), **kw(ex)))   # whole-number line
    assert r["matched"] == 0


def test_two_books_or_disagreeing_books_are_not_a_price(logs):
    ex = Kalshi(logs, yes_bid="0.50", yes_ask="0.54")
    c, s = client(ex)
    r = run(bot.scan_sharp("nba", s, client=c, quotes=quotes(ex, books=BOOKS[:2]), **kw(ex)))
    assert r["matched"] == 0 and r["unmatched"]["fewer than the minimum number of books on the exact line"] == 3
    stale = quotes(ex, books=BOOKS[:3]) + quotes(ex, over=200, under=-250, books=("espnbet",))
    r = run(bot.scan_sharp("nba", s, client=client(ex)[0], quotes=stale, **kw(ex)))
    assert r["matched"] == 0 and r["unmatched"]["books disagree (stale or bad line)"] == 3


def test_pregame_cutoff_and_injury_gate(logs):
    ex = Kalshi(logs, yes_bid="0.50", yes_ask="0.54", size="5000.00")
    c, s = client(ex)
    r = run(bot.scan_sharp("nba", s, client=c, quotes=quotes(ex, hours=0.2), **kw(ex)))       # 12 minutes to the start
    assert r["opportunities"] == [] and all("pre-game only" in o["reasons"][0] for o in r["rows"])
    inj = __import__("pandas").DataFrame([dict(name_key=ex.players[0].lower(), status="out")])
    r = run(bot.scan_sharp("nba", s, client=client(ex)[0], quotes=quotes(ex), **kw(ex, injuries=inj)))
    hurt = [o for o in r["rows"] if o["player"] == ex.players[0]]
    assert len(hurt) == 1 and hurt[0]["action"] == "NO BET" and "listed out" in hurt[0]["reasons"][0]
    assert len(r["opportunities"]) == 2


def test_no_key_falls_back_to_labelled_mock_and_fixture_is_used_when_given(logs, tmp_path):
    ex = Kalshi(logs, yes_bid="0.50", yes_ask="0.54", size="5000.00")
    c, s = client(ex)
    r = run(bot.scan_sharp("nba", s, client=c, **kw(ex)))
    assert r["source"] == "mock" and r["matched"] == 3 and any("MOCK SPORTSBOOK DATA" in n for n in r["notes"])
    assert all(abs(o["fair"] - 0.52) < 0.02 for o in r["rows"]) and "MOCK" in bot.render_sharp(r)
    start = dt.datetime.combine(ex.day.date() + dt.timedelta(days=1), dt.time(0, 30), dt.timezone.utc).isoformat().replace("+00:00", "Z")
    ev = dict(id="e", commence_time=start, away_team="Atlanta Hawks", home_team="Boston Celtics", bookmakers=[
        dict(key=b, markets=[dict(key="player_points", outcomes=[dict(name="Over", description=p, price=-150, point=14.5),
                                                                dict(name="Under", description=p, price=125, point=14.5)]) for p in ex.players[:1]])
        for b in BOOKS])
    f = tmp_path / "odds.json"
    f.write_text(json.dumps([ev]))
    c, s = client(ex, odds_fixture=str(f))
    r = run(bot.scan_sharp("nba", s, client=c, **kw(ex, now=0.0)))
    assert r["source"] == "fixture" and r["matched"] == 1 and r["rows"][0]["player"] == ex.players[0]


# ---------------------------------------------------------------- stale-quote protection
def resting(ex, side="yes", p_fair=None, hours=6.0, now=1_800_000_000.0):
    key = ["nba", ex.day.date().isoformat(), "ATL", "BOS", S.player_key(ex.players[0]), "pts", 15]
    return dict(order_id="r1", ticker="T", side=side, price="0.53", p_fair=fair_of() if p_fair is None else p_fair, key=key,
                commence=now + hours * 3600)


class Canceller:
    def __init__(self):
        self.cancelled = []

    async def cancel_order(self, oid):
        self.cancelled.append(oid)
        return {}


def book_at(ex, **k):
    return S.SharpBook(S.consensus(quotes(ex, **k)), "provided")


def test_bid_is_pulled_when_fair_value_drops_a_cent_and_a_half(logs):
    ex, c = Kalshi(logs), Canceller()
    o = resting(ex)                                                                          # posted with fair value 58.7c
    kept, gone = run(bot.cancel_stale_orders(c, [o], book_at(ex, over=-145, under=120), now=1_800_000_000.0))
    assert kept == [o] and gone == [] and c.cancelled == []                                  # fell 0.8c: stays
    kept, gone = run(bot.cancel_stale_orders(c, [o], book_at(ex, over=-140, under=115), now=1_800_000_000.0))
    assert kept == [] and c.cancelled == ["r1"] and "fair value fell" in gone[0]["cancel_reason"]      # fell 1.7c: pulled
    c2 = Canceller()
    kept, _ = run(bot.cancel_stale_orders(c2, [o], book_at(ex, over=-170, under=140), now=1_800_000_000.0))
    assert kept == [o] and c2.cancelled == []                                                # fair value ROSE: a YES bid is safer, not staler


def test_no_side_bid_is_judged_on_its_own_side(logs):
    ex, c = Kalshi(logs), Canceller()
    o = resting(ex, side="no", p_fair=1 - fair_of())
    kept, gone = run(bot.cancel_stale_orders(c, [o], book_at(ex, over=-170, under=140), now=1_800_000_000.0))     # YES up = NO down
    assert kept == [] and c.cancelled == ["r1"]


def test_bid_is_pulled_when_a_book_pulls_the_line(logs):
    ex = Kalshi(logs)
    o = resting(ex)
    c = Canceller()
    kept, gone = run(bot.cancel_stale_orders(c, [o], book_at(ex, books=BOOKS[:2]), now=1_800_000_000.0))          # 4 books -> 2
    assert kept == [] and c.cancelled == ["r1"] and "no trusted consensus" in gone[0]["cancel_reason"]
    c = Canceller()
    kept, gone = run(bot.cancel_stale_orders(c, [o], book_at(ex, players=ex.players[1:]), now=1_800_000_000.0))    # this player is off the board
    assert kept == [] and c.cancelled == ["r1"] and "pulled the line off the board" in gone[0]["cancel_reason"]
    c = Canceller()
    kept, gone = run(bot.cancel_stale_orders(c, [o], book_at(ex, point=15.5), now=1_800_000_000.0))                # books moved to another line
    assert kept == [] and c.cancelled == ["r1"]


def test_all_bids_are_pulled_before_tipoff(logs):
    ex, c = Kalshi(logs), Canceller()
    o = resting(ex, hours=1.0)
    sharp = book_at(ex)
    kept, _ = run(bot.cancel_stale_orders(c, [o], sharp, now=1_800_000_000.0 + 44 * 60))      # 16 minutes out: stays
    assert kept == [o]
    kept, gone = run(bot.cancel_stale_orders(c, [o], sharp, now=1_800_000_000.0 + 45 * 60))   # 15 minutes out: pulled
    assert kept == [] and c.cancelled == ["r1"] and "15 minutes of the start" in gone[0]["cancel_reason"]
    paper = Canceller()
    kept, gone = run(bot.cancel_stale_orders(paper, [o], sharp, now=1_800_000_000.0 + 50 * 60, paper=True))
    assert kept == [] and len(gone) == 1 and paper.cancelled == []                            # paper: recorded, nothing sent


# ---------------------------------------------------------------- trading loop
def test_paper_trading_sends_nothing_and_tracks_its_paper_bids(logs, tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "DATA", tmp_path)
    ex = Kalshi(logs, yes_bid="0.50", yes_ask="0.54", size="5000.00")
    c, s = client(ex)
    feed = lambda cycle: quotes(ex) if cycle == 0 else quotes(ex, over=-130, under=108)       # fair value falls 3c on the second look
    slept = []

    async def nap(x):
        slept.append(x)

    r = run(bot.trade_sharp("nba", s, client=c, cycles=2, quote_feed=feed, sleep=nap, **kw(ex)))
    assert r["status"] == "ok" and ex.orders == [] and all(m == "GET" for m, _, _ in ex.calls)
    first = [o for o in r["orders"] if o["state"] == "paper"]
    assert len(first) >= 3 and all(o["route"] == "maker" for o in first[:3])
    assert len(r["cancelled"]) == 3 and all("fair value fell" in g["cancel_reason"] for g in r["cancelled"])
    assert slept == [s.consensus_poll_seconds]
    assert (tmp_path / "orders_paper.jsonl").exists()


def test_demo_trading_posts_maker_bids_then_pulls_them_when_the_books_move(logs, tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "DATA", tmp_path)
    ex = Kalshi(logs, yes_bid="0.50", yes_ask="0.54", size="5000.00")
    posted = []
    inner = ex.__call__

    def exchange(req):                                                                        # orders rest instead of executing
        if req.method == "POST" and req.url.path.endswith("/portfolio/events/orders"):
            body = json.loads(req.content)
            ex.orders.append(body)
            oid = f"m{len(ex.orders)}"
            posted.append(dict(order_id=oid, client_order_id=body["client_order_id"], created_time="2099-01-01T00:00:00Z"))
            return __import__("httpx").Response(201, json={"order": {"order_id": oid, "status": "resting"}})
        if req.method == "GET" and req.url.path.endswith("/portfolio/orders"):
            return __import__("httpx").Response(200, json={"orders": list(posted)})
        return inner(req)

    import httpx
    from tests.test_bot import FakeSleep, Signer, Ed25519PrivateKey, KalshiClient
    sl = FakeSleep()
    s = config.Settings(paper_mode=False)
    c = KalshiClient(s, Signer("k", Ed25519PrivateKey.generate()), transport=httpx.MockTransport(exchange), sleep=sl, clock=lambda: sl.t)
    feed = lambda cycle: quotes(ex) if cycle == 0 else quotes(ex, books=BOOKS[:2])            # second look: two books pulled the line
    note = Notifier(s)
    r = run(bot.trade_sharp("nba", s, client=c, cycles=2, quote_feed=feed, sleep=sl, notifier=note, **kw(ex)))
    assert r["status"] == "ok" and len(ex.orders) == 3
    o = ex.orders[0]
    assert o["post_only"] is True and o["time_in_force"] == "good_till_canceled" and o["side"] == "bid" and o["price"] == "0.5300"
    assert o["expiration_time"] == int(1_800_000_000 + 6 * 3600 - 15 * 60)                    # the exchange pulls it at the cutoff too
    deleted = [p for m, p, _ in ex.calls if m == "DELETE"]
    assert sorted(deleted) == [f"/portfolio/events/orders/m{i}" for i in (1, 2, 3)]
    assert len(r["cancelled"]) == 3 and r["resting"] == [] and json.loads((tmp_path / "resting_demo.json").read_text()) == []
    assert any("pulled resting YES bid" in t for t in note.sent)


def test_production_never_trades_on_mock_prices_and_needs_every_switch(logs, tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "DATA", tmp_path)
    ex = Kalshi(logs, yes_bid="0.50", yes_ask="0.54", size="5000.00")
    c, s = client(ex, signer=True, env="prod", paper_mode=False, live_trading_enabled=True)
    r = run(bot.trade_sharp("nba", s, client=c, cli_env="prod", confirm_live=False, **kw(ex)))
    assert r["status"] == "refused" and ex.calls == []
    c.allow_live_orders = True
    r = run(bot.trade_sharp("nba", s, client=c, cli_env="prod", confirm_live=True, **kw(ex)))  # every switch on, but no sportsbook key
    assert r["status"] == "refused" and r["reason"] == "mock sportsbook data" and ex.orders == []
    for v in ("KALSHI_ENV", "LIVE_TRADING_ENABLED", "PAPER_MODE", "KALSHI_API_KEY_ID", "KALSHI_PRIVATE_KEY_PATH"):
        monkeypatch.delenv(v, raising=False)
    assert cli.main(["--sport", "nba", "--mode", "trade", "--env", "prod", "--confirm-live", "--signal", "sharp_consensus"]) == 2
    with pytest.raises(SystemExit):
        cli.main(["--sport", "nba", "--mode", "scan", "--signal", "vibes"])


# ---------------------------------------------------------------- combos
def test_combo_uses_book_marginals_and_measured_correlation(logs):
    cm = CorrelationModel("nba", {("same", "*", "pts", "*", "reb"): (0.4, 5000)})
    a = Leg("g", "ATL", "p1", "pts", "yes", prob=0.587, ticker="A", event_ticker="EA", price=0.54, label="a")
    b = Leg("g", "ATL", "p1", "reb", "yes", prob=0.50, ticker="B", event_ticker="EB", price=0.50, label="b")
    c = CB.sharp_combos([a, b], cm, E.Limits())[0]
    assert c.indep_p == pytest.approx(0.587 * 0.50) and c.joint_p > c.indep_p and c.lift > 1.1
    lim = E.Limits(min_ev_pct_combo=5.0)
    good, bad = CB.judge_quote(c.joint_p, c.max_fair_price, lim), CB.judge_quote(c.joint_p, c.max_fair_price + __import__("decimal").Decimal("0.001"), lim)
    assert good["accept"] and good["net_ev_pct"] >= 5.0 and good["break_even"] > float(c.max_fair_price)      # the fee is in the break-even
    assert not bad["accept"] and "combo minimum" in bad["reason"]
    assert CB.judge_quote(0.3, "1.2", lim)["accept"] is False


def test_scan_builds_combos_from_sharp_legs(logs):
    ex = Kalshi(logs, yes_bid="0.50", yes_ask="0.54", size="5000.00")
    c, s = client(ex)
    cm = CorrelationModel("nba", {("team", "*", "pts", "*", "pts"): (0.3, 5000)})
    r = run(bot.scan_sharp("nba", s, client=c, quotes=quotes(ex), **kw(ex, corr=cm)))
    assert r["combos"] == []                                    # three points markets in one game are one event: Kalshi allows one leg
    listing = ex.market
    ex.market = lambda series, who, i: dict(listing(series, who, i), event_ticker=f"{series}-{ex.code}-E{i}")   # as if different events
    r = run(bot.scan_sharp("nba", s, client=client(ex)[0], quotes=quotes(ex), **kw(ex, corr=cm)))
    assert r["combos"] and r["combos"][0]["lift"] > 1.05
    top = r["combos"][0]
    assert top["joint_p"] > top["if_independent"] == pytest.approx(fair_of() ** len(top["legs"]), abs=2e-3)
    assert "walk away above" in bot.render_sharp(r)


def test_correlation_table_round_trips(tmp_path):
    cm = CorrelationModel("nfl", {("team", "QB", "pass_yds", "WR", "rec_yds"): (0.41, 900)}, True, {"a b": "QB"})
    cm.to_json(tmp_path / "c.json")
    back = CorrelationModel.from_json(tmp_path / "c.json")
    assert back.table == cm.table and back.by_position and back.positions == {"a b": "QB"}
    assert CorrelationModel.from_json(tmp_path / "missing.json") is None
