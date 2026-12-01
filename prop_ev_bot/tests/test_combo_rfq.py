import json
from decimal import Decimal as D

import httpx
import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src import config
from src.kalshi import fees
from src.kalshi.auth import Signer
from src.kalshi.client import KalshiClient
from src.kalshi.mve_rfq import ComboTrader, quote_cost
from src.models.correlation import CorrelationModel, Leg
from src.strategy import combo_builder as B
from src.strategy import ev_engine as E
from tests.conftest import run
from tests.test_client import FakeSleep

LIM = E.Limits(bankroll=1000, min_ev_pct_combo=5.0, min_contracts=5)
SIGNER = Signer("key-id", Ed25519PrivateKey.generate())
LEGS = [{"market_ticker": "KXNFLPASSYDS-26DEC06DETATL-DETJGOFF16-250", "event_ticker": "KXNFLPASSYDS-26DEC06DETATL", "side": "yes"},
        {"market_ticker": "KXNFLRECYDS-26DEC06DETATL-DETASTBROWN14-70", "event_ticker": "KXNFLRECYDS-26DEC06DETATL", "side": "yes"}]


def leg(i, game="g1", team="DET", stat="pass_yds", pos="QB", p=0.5, price=0.5, side="yes"):
    return Leg(game, team, str(i), stat, side, pos, p, ticker=f"T{i}", event_ticker=f"E-{stat}-{game}", price=price, label=f"leg{i}")


def corr_model(rho):
    cm = CorrelationModel("nfl")
    cm.by_position = True
    cm.table = {("team", "QB", "pass_yds", "WR", "rec_yds"): (rho, 5000)}
    return cm


# ---------------------------------------------------------------- combo builder
def test_correlated_legs_are_worth_more_than_their_product():
    a, b = leg(1), leg(2, stat="rec_yds", pos="WR")
    plus = B.price_combo([a, b], corr_model(0.5), LIM)
    none = B.price_combo([a, b], corr_model(0.0), LIM)
    assert none.joint_p == pytest.approx(0.25, abs=2e-3) and none.lift == pytest.approx(1.0, abs=0.01)
    assert plus.joint_p == pytest.approx(0.25 + np.arcsin(0.5) / (2 * np.pi), abs=2e-3) and plus.lift > 1.3
    assert plus.max_fair_price > none.max_fair_price
    assert plus.reference_price == pytest.approx(0.25)
    opposite = B.price_combo([a, leg(2, stat="rec_yds", pos="WR", side="no")], corr_model(0.5), LIM)
    assert opposite.joint_p < 0.25 and opposite.lift < 1                                     # a NO leg flips the sign


def test_walk_away_price_leaves_the_required_edge_after_the_fee():
    c = B.price_combo([leg(1), leg(2, stat="rec_yds", pos="WR")], corr_model(0.5), LIM)
    be = lambda px: float(fees.break_even_prob(px, 100))
    assert (c.joint_p - be(c.max_fair_price)) / be(c.max_fair_price) >= 0.05
    assert (c.joint_p - be(c.max_fair_price + D("0.001"))) / be(c.max_fair_price + D("0.001")) < 0.05
    assert c.max_fair_price % D("0.001") == 0 and c.max_fair_price < D(str(c.joint_p))
    assert c.contracts >= 5 and c.stake <= 20.0 + 1e-9                                       # 2% of bankroll


def test_kalshi_combo_rules_are_checked_before_asking():
    a = leg(1)
    assert B.legal([a, leg(2, stat="rec_yds")])[0]
    assert "2 to" in B.legal([a])[1]
    assert "duplicated_legs" in B.legal([a, a])[1]
    same_event = leg(3)
    same_event.event_ticker = a.event_ticker
    assert "one leg per event" in B.legal([a, same_event])[1]
    twin = leg(1, stat="pass_yds")
    twin.ticker, twin.event_ticker = "T1-other-line", "E-other"
    assert "conflicting_leg_outcomes" in B.legal([a, twin])[1]
    crowd = [leg(i, stat=f"s{i}") for i in range(4)]
    assert "legs from one game" in B.legal(crowd)[1]


def test_build_ranks_helping_combos_and_drops_the_rest():
    legs = [leg(1, p=0.55, price=0.50), leg(2, stat="rec_yds", pos="WR", p=0.52, price=0.50),
            leg(3, game="g2", team="KC", stat="rush_yds", pos="RB", p=0.50, price=0.50)]
    out = B.build(legs, corr_model(0.5), LIM, sizes=(2, 3), min_lift=1.05)
    assert len(out) >= 1 and {l.label for l in out[0].legs} >= {"leg1", "leg2"}
    assert all(c.lift >= 1.05 for c in out)
    assert B.build(legs, corr_model(0.0), LIM, min_lift=1.05) == []                          # independent legs: nothing to request


# ---------------------------------------------------------------- quote reading
def test_quote_price_is_the_worse_of_both_readings():
    assert quote_cost({"yes_bid_dollars": "0.150", "no_bid_dollars": "0.800"}) == (D("0.200"), "no", "maker_bid")
    assert quote_cost({"yes_bid_dollars": "0.150", "no_bid_dollars": "0.800"}, "requester_side") == (D("0.200"), "yes", "requester_side")
    assert quote_cost({"yes_bid_dollars": "0.300", "no_bid_dollars": "0.800"})[0] == D("0.300")
    assert quote_cost({"yes_bid_dollars": "0.000", "no_bid_dollars": "0.800"})[0] is None      # a declined side is never guessed at
    assert quote_cost({"yes_bid_dollars": "0.150", "no_bid_dollars": "0.00"})[0] is None


def test_quote_size_fields_settle_the_reading():
    q = {"yes_bid_dollars": "0.150", "no_bid_dollars": "0.800", "rfq_target_cost_dollars": "10.00"}
    assert quote_cost({**q, "yes_contracts_fp": "50.00"}, "requester_side")[1:] == ("no", "maker_bid")        # 10 / 50 = 0.20 = 1 - no_bid
    assert quote_cost({**q, "yes_contracts_fp": "66.67"}, "maker_bid")[1:] == ("yes", "requester_side")       # 10 / 66.67 = 0.15 = yes_bid


# ---------------------------------------------------------------- RFQ engine against a mocked Kalshi
class Exchange:
    """Just enough of Kalshi's combo endpoints to check what the bot sends and when."""
    def __init__(self, quotes, position="1.00", create_error=None):
        self.quotes, self.position, self.create_error, self.calls = quotes, position, create_error, []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        path, body = req.url.path.replace("/trade-api/v2", ""), json.loads(req.content or b"{}")
        self.calls.append((req.method, path, body))
        assert req.headers.get("KALSHI-ACCESS-SIGNATURE") and req.headers.get("KALSHI-ACCESS-KEY") == "key-id"
        if req.method == "POST" and path.startswith("/multivariate_event_collections/"):
            if self.create_error:
                return httpx.Response(400, json={"error": {"code": self.create_error, "message": "rejected"}})
            return httpx.Response(200, json={"event_ticker": "KXMVE-1", "market_ticker": "KXMVE-1-ABC"})
        if req.method == "POST" and path == "/communications/rfqs":
            return httpx.Response(201, json={"id": "rfq-1"})
        if req.method == "GET" and path == "/communications/quotes":
            return httpx.Response(200, json={"quotes": self.quotes})
        if req.method == "PUT" and path.endswith("/accept"):
            return httpx.Response(204)
        if req.method == "DELETE":
            return httpx.Response(204)
        if req.method == "GET" and path == "/portfolio/positions":
            return httpx.Response(200, json={"market_positions": [{"ticker": "KXMVE-1-ABC", "position_fp": self.position}]})
        return httpx.Response(404, json={"error": {"code": "not_found", "message": path}})

    def sent(self, method, part):
        return [c for c in self.calls if c[0] == method and part in c[1]]


def trader(ex, paper=False, env="demo", **kw):
    sl = FakeSleep()
    s = config.Settings(env=env, paper_mode=paper)
    c = KalshiClient(s, SIGNER, transport=httpx.MockTransport(ex), sleep=sl, clock=lambda: sl.t)
    return ComboTrader(c, sleep=sl, clock=lambda: sl.t, **kw), sl


def test_combo_market_and_rfq_are_created_with_the_documented_bodies():
    ex = Exchange([{"quote_id": "q1", "status": "open", "yes_bid_dollars": "0.150", "no_bid_dollars": "0.820"}])
    t, _ = trader(ex)
    r = run(t.execute("KXMVESPORTS", LEGS, 40, "0.200"))
    create = ex.sent("POST", "/multivariate_event_collections/KXMVESPORTS")[0][2]
    assert create == {"selected_markets": LEGS}
    assert ex.sent("POST", "/communications/rfqs")[0][2] == {"market_ticker": "KXMVE-1-ABC", "rest_remainder": False, "contracts_fp": "40.00"}
    assert r.status == "accepted" and r.market_ticker == "KXMVE-1-ABC" and r.rfq_id == "rfq-1" and r.price == D("0.180")


def test_quote_at_or_below_fair_is_accepted_on_the_right_side():
    ex = Exchange([{"quote_id": "bad", "status": "open", "yes_bid_dollars": "0.100", "no_bid_dollars": "0.700"},
                   {"quote_id": "good", "status": "open", "yes_bid_dollars": "0.150", "no_bid_dollars": "0.800"},
                   {"quote_id": "gone", "status": "cancelled", "yes_bid_dollars": "0.010", "no_bid_dollars": "0.950"}])
    t, _ = trader(ex)
    r = run(t.execute("KXMVESPORTS", LEGS, 40, "0.200"))                                      # 1 - 0.800 = 0.200 <= 0.200
    acc = ex.sent("PUT", "/accept")
    assert r.status == "accepted" and r.quote_id == "good" and len(acc) == 1
    assert acc[0][1] == "/communications/rfqs/rfq-1/quotes/good/accept" and acc[0][2] == {"accepted_side": "no"}
    assert not t.halted


def test_quote_above_fair_is_rejected_and_the_rfq_left_to_expire():
    ex = Exchange([{"quote_id": "q1", "status": "open", "yes_bid_dollars": "0.150", "no_bid_dollars": "0.799"}])
    t, sl = trader(ex, wait_s=3.0, poll_s=0.5)
    r = run(t.execute("KXMVESPORTS", LEGS, 40, "0.200"))                                      # 0.201 > 0.200
    assert r.status == "rejected_price" and r.price == D("0.201") and "left to expire" in r.detail
    assert ex.sent("PUT", "/accept") == [] and ex.sent("DELETE", "/communications/rfqs") == []
    assert len(ex.sent("GET", "/communications/quotes")) >= 6 and sl.t >= 3.0                 # it kept listening for a better quote
    t2, _ = trader(ex, wait_s=1.0, on_reject="delete")
    run(t2.execute("KXMVESPORTS", LEGS, 40, "0.200"))
    assert len(ex.sent("DELETE", "/communications/rfqs/rfq-1")) == 1


def test_no_quotes_means_no_trade():
    ex = Exchange([])
    t, _ = trader(ex, wait_s=1.0)
    r = run(t.execute("KXMVESPORTS", LEGS, 40, "0.200"))
    assert r.status == "no_quotes" and ex.sent("PUT", "/accept") == []


def test_exchange_rejection_of_the_legs_is_reported_not_retried():
    ex = Exchange([], create_error="invalid_market_combination")
    t, _ = trader(ex)
    r = run(t.execute("KXMVESPORTS", LEGS, 40, "0.200"))
    assert r.status == "error" and "invalid_market_combination" in r.detail
    assert len(ex.sent("POST", "/multivariate_event_collections")) == 1 and ex.sent("POST", "/communications/rfqs") == []


def test_fill_on_the_wrong_side_halts_combo_trading():
    ex = Exchange([{"quote_id": "q1", "status": "open", "yes_bid_dollars": "0.150", "no_bid_dollars": "0.820"}], position="-40.00")
    t, _ = trader(ex)
    r = run(t.execute("KXMVESPORTS", LEGS, 40, "0.200"))
    assert r.status == "wrong_side" and t.halted
    again = run(t.execute("KXMVESPORTS", LEGS, 40, "0.200"))
    assert again.status == "halted" and len(ex.sent("PUT", "/accept")) == 1


def test_paper_mode_and_dry_run_send_nothing():
    ex = Exchange([{"quote_id": "q1", "status": "open", "yes_bid_dollars": "0.150", "no_bid_dollars": "0.820"}])
    t, _ = trader(ex, paper=True)
    r = run(t.execute("KXMVESPORTS", LEGS, 40, "0.200"))
    assert r.status == "not_created" and "PAPER_MODE" in r.detail and ex.calls == []
    t, _ = trader(ex)
    assert run(t.execute("KXMVESPORTS", LEGS, 40, "0.200", dry_run=True)).status == "dry_run" and ex.calls == []
    assert run(t.execute("KXMVESPORTS", LEGS, 0, "0.200")).status == "not_created"
    prod, _ = trader(ex, env="prod")                                                          # prod without the live switches
    assert run(prod.execute("KXMVESPORTS", LEGS, 40, "0.200")).status == "not_created" and ex.calls == []


def test_collection_is_chosen_by_its_events_and_size():
    cols = [{"collection_ticker": "A", "associated_event_tickers": ["KXNFLPASSYDS-26DEC06DETATL"], "size_min": 2, "size_max": 10},
            {"collection_ticker": "B", "associated_event_tickers": [l["event_ticker"] for l in LEGS], "size_min": 2, "size_max": 10},
            {"collection_ticker": "C", "associated_event_tickers": [l["event_ticker"] for l in LEGS], "size_min": 3, "size_max": 10}]
    assert ComboTrader.pick_collection(cols, LEGS)["collection_ticker"] == "B"
    assert ComboTrader.pick_collection(cols[:1], LEGS) is None
