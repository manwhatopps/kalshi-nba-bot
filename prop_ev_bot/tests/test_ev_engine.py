from decimal import Decimal as D

import pytest

from src.kalshi import fees
from src.kalshi.client import OrderBook
from src.strategy import ev_engine as E

LIM = E.Limits(bankroll=1000, kelly_fraction=0.25, max_trade_pct=2.0, min_ev_pct=3.0, min_liquidity_usd=20, min_contracts=5, max_spread=0.15)


def book(yes_bids, no_bids):
    f = lambda rows: tuple(sorted(((D(p), D(q)) for p, q in rows), reverse=True))
    return OrderBook("T", f(yes_bids), f(no_bids))


def test_vwap_walks_the_book():
    asks = [(D("0.50"), D("10")), (D("0.52"), D("10")), (D("0.60"), D("100"))]
    assert E.vwap(asks, 10) == (D("0.50"), D("10"), D("0.50"))
    avg, got, worst = E.vwap(asks, 25)
    assert got == 25 and worst == D("0.60") and avg == (D("5.0") + D("5.2") + D("3.0")) / 25
    assert E.vwap(asks, 500)[1] == 120
    assert E.depth_usd(asks, 0.03) == pytest.approx(10.2)


def test_taker_bet_with_real_edge_is_sized_by_quarter_kelly_and_capped():
    b = book([("0.49", "500")], [("0.50", "500")])                          # yes ask 0.50, yes bid 0.49
    o = E.evaluate("T", 0.60, b, lim=LIM)[0]
    assert o.ok and o.side == "yes" and o.route == "taker" and o.price == D("0.50")
    be = float(fees.break_even_prob("0.50", o.contracts))
    assert o.break_even == pytest.approx(be) and be > 0.5
    assert o.net_ev_pct == pytest.approx((0.60 - be) / be * 100)
    assert o.kelly == pytest.approx((0.60 - be) / (1 - be), abs=2e-3)
    assert o.stake <= 20.0 + 1e-9 and o.stake > 19.0                         # 2% of bankroll binds before quarter Kelly (4.4%)
    assert o.fee == fees.order_fee("0.50", o.contracts)


def test_no_side_is_chosen_when_the_model_is_below_the_market():
    b = book([("0.49", "500")], [("0.50", "500")])                          # no ask = 1 - 0.49 = 0.51
    o = E.evaluate("T", 0.35, b, lim=LIM)[0]
    assert o.ok and o.side == "no" and o.price == D("0.51") and o.p_model == pytest.approx(0.65)


def test_fee_turns_a_thin_edge_into_no_bet():
    b = book([("0.49", "500")], [("0.50", "500")])                          # one-cent spread: taker only
    opp = E.evaluate("T", 0.52, b, lim=LIM)
    assert not any(o.ok for o in opp)
    assert "minimum" in opp[0].reasons[0]
    raw_edge = (0.52 - 0.50) / 0.50 * 100
    assert raw_edge > LIM.min_ev_pct > opp[0].net_ev_pct                    # +4% before the fee, under 3% after it


def test_slippage_shrinks_the_order_to_what_still_clears():
    b = book([("0.40", "500")], [("0.50", "8"), ("0.42", "500")])            # yes asks: 8 @ 0.50, then 500 @ 0.58
    lim = E.Limits(bankroll=5000, max_trade_pct=2.0, min_ev_pct=3.0, min_liquidity_usd=1, min_contracts=5, maker_min_spread=9)
    o = E.evaluate("T", 0.56, b, lim=lim)[0]
    assert o.ok and o.contracts == 8 and o.price == D("0.50")                # the 0.58 level would be -EV: stop at the first level
    thin = E.evaluate("T", 0.56, book([("0.40", "500")], [("0.50", "3"), ("0.42", "500")]), lim=lim)[0]
    assert not thin.ok and "minimum lot" in " ".join(thin.reasons)


def test_liquidity_guard():
    b = book([("0.48", "500")], [("0.50", "20")])                           # only $10 offered
    o = E.evaluate("T", 0.65, b, lim=E.Limits(min_liquidity_usd=50, maker_min_spread=9))[0]
    assert not o.ok and "offered near the best price" in " ".join(o.reasons)


def test_maker_route_wins_on_a_wide_spread_and_pays_the_series_maker_fee():
    b = book([("0.40", "300")], [("0.50", "300")])                          # yes: bid 0.40, ask 0.50 -> spread 10c
    o = E.evaluate("T", 0.50, b, lim=LIM)[0]
    assert o.ok and o.route == "maker" and o.price == D("0.41") and o.fee == 0
    assert o.p_eff == pytest.approx(0.50 - 0.04)                            # mid 0.45, bid 0.41: the 4c saving is not counted as edge
    at_mid = E.evaluate("T", 0.45, b, lim=LIM)                              # a probability equal to the mid: no edge from resting
    assert not any(x.ok for x in at_mid)
    m = E.evaluate("T", 0.50, b, lim=LIM, fee_type="quadratic_with_maker_fees")[0]
    assert m.route == "maker" and m.fee == fees.order_fee("0.41", m.contracts, fee_type="quadratic_with_maker_fees", role="maker") > 0
    assert m.net_ev_pct < o.net_ev_pct
    tight = E.evaluate("T", 0.53, book([("0.49", "300")], [("0.50", "300")]), lim=LIM)[0]
    assert tight.route == "taker"                                            # spread under 2c: no resting order considered


def test_fee_multiplier_changes_the_decision():
    b = book([("0.49", "500")], [("0.50", "500")])
    assert E.evaluate("T", 0.535, b, lim=LIM, multiplier=1)[0].ok
    assert not E.evaluate("T", 0.535, b, lim=LIM, multiplier=2)[0].ok


def test_protected_contract_is_priced_by_its_own_rule_only():
    b = book([("0.49", "500")], [("0.50", "500")])
    std = E.evaluate("T", 0.53, b, lim=LIM, protected=False, protected_gap=0.04)[0]
    prot = E.evaluate("T", 0.53, b, lim=LIM, protected=True, protected_gap=0.04)
    yes = next(o for o in prot if o.side == "yes")
    no = next(o for o in prot if o.side == "no")
    assert std.p_eff == pytest.approx(std.p_model)                           # the gap is ignored for a standard contract
    assert yes.p_eff == pytest.approx(0.53 + 0.04 * 0.50)                    # refund helps the YES buyer
    assert no.p_eff == pytest.approx(0.47 - 0.04 * (1 - 0.51))               # and costs the NO buyer
    assert yes.meta["protected"] is True and std.meta["protected"] is False


def test_exposure_limits_and_daily_stop():
    b = book([("0.48", "5000")], [("0.50", "5000")])
    st = E.RiskState(1000)
    first = E.evaluate("T", 0.62, b, lim=LIM, state=st, game="G", player="P")[0]
    st.add("G", "P", first.stake)
    second = E.evaluate("T2", 0.62, b, lim=LIM, state=st, game="G", player="P")[0]
    assert second.stake <= 30 - first.stake + 1e-6                           # 3% per player
    st.add("G", "P", second.stake)
    other = E.evaluate("T3", 0.62, b, lim=LIM, state=st, game="G", player="Q")[0]
    assert other.stake <= 50 - first.stake - second.stake + 1e-6             # 5% per game
    for i in range(3):
        st.add(f"G{i}", f"R{i}", 20.0)
    assert st.room(LIM, "new", "new") == pytest.approx(0.0, abs=1e-9)        # 6% of bankroll is already at risk today
    st2 = E.RiskState(1000, day_pnl=-60.0)
    o = E.evaluate("T", 0.70, b, lim=LIM, state=st2)[0]
    assert st2.halted(LIM) and not o.ok and "daily loss limit" in o.reasons[0]


def test_walk_away_price():
    px = E.max_price_for_ev(0.20, 5.0)
    ev_at = lambda p: (0.20 - float(fees.break_even_prob(p, 100))) / float(fees.break_even_prob(p, 100)) * 100
    assert ev_at(px) >= 5.0 > ev_at(px + D("0.001"))
    assert E.max_price_for_ev(0.20, 5.0, fee_type="quadratic", multiplier=2) < px
    assert E.max_price_for_ev(0.001, 5.0) == 0


def test_an_edge_too_good_to_be_true_is_refused():
    b = book([("0.49", "5000")], [("0.50", "5000")])
    o = E.evaluate("T", 0.80, b, lim=LIM)[0]                                 # +55% "edge" at a liquid, tight price: a data error
    assert not o.ok and "implausibly large" in " ".join(o.reasons)
    assert E.evaluate("T", 0.58, b, lim=LIM)[0].ok


def test_no_resting_bid_into_a_market_with_no_real_price():
    wide = book([("0.01", "500")], [("0.35", "500")])                        # bid 0.01, ask 0.65
    lim = E.Limits(min_liquidity_usd=1, max_ev_pct=1e9)                      # default max_spread 0.06
    assert all(o.route == "taker" for o in E.evaluate("T", 0.33, wide, lim=lim))
    assert not any(o.ok for o in E.evaluate("T", 0.33, wide, lim=lim))       # 0.33 against a 0.65 ask: nothing to do
