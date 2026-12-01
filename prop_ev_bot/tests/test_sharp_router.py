"""Maker-first / taker routing against a sportsbook fair value."""
from decimal import Decimal as D

import pytest

from src.kalshi import fees
from src.kalshi.client import OrderBook
from src.strategy import ev_engine as E

LIM = E.Limits(bankroll=1000, kelly_fraction=0.25, max_trade_pct=2.0, min_liquidity_usd=50, min_contracts=5, min_taker_ev_pct=2.5, min_maker_ev_pct=2.0)


def book(yes_bid, yes_ask, size="2000"):
    """A one-level book quoted in YES terms."""
    return OrderBook("T", ((D(yes_bid), D(size)),), ((1 - D(yes_ask), D(size)),))


def side(opps, s):
    return next(o for o in opps if o.side == s)


# ---------------------------------------------------------------- maker pricing
def test_maker_bid_keeps_the_required_edge_below_fair_value_with_zero_fee():
    px, why = E.maker_bid(0.50, D("0.40"), D("0.60"))
    assert px == D("0.49") and why == ""                                   # 0.50 / 1.02 = 0.4902 -> 49c
    assert (0.50 - float(px)) / float(px) >= 0.02 > (0.50 - 0.50) / 0.50   # one tick higher would leave no edge
    assert px < D("0.50")                                                  # strictly below fair value


def test_maker_fee_series_lowers_the_bid_by_the_exact_maker_fee():
    free, _ = E.maker_bid(0.50, D("0.40"), D("0.60"))
    paid, _ = E.maker_bid(0.50, D("0.40"), D("0.60"), fee_type="quadratic_with_maker_fees")
    assert paid == D("0.48") < free                                        # maker fee 0.0175 x P x (1-P) = 0.44c per contract at 48c
    fee = float(fees.fee_per_contract(paid, 100, fee_type="quadratic_with_maker_fees", role="maker"))
    assert fee == pytest.approx(0.0175 * 0.48 * 0.52, abs=1e-4)
    assert (0.50 - (float(paid) + fee)) / (float(paid) + fee) >= 0.02
    up = float(paid) + 0.01
    fee_up = float(fees.fee_per_contract(up, 100, fee_type="quadratic_with_maker_fees", role="maker"))
    assert (0.50 - (up + fee_up)) / (up + fee_up) < 0.02                   # 49c would not keep 2% after the fee


def test_the_spread_is_never_credited_as_edge():
    """Same fair value, three very different Kalshi spreads: the bid and its edge do not change."""
    out = []
    for bid, ask in (("0.45", "0.55"), ("0.30", "0.90"), ("0.48", "0.51")):
        o = side(E.route("T", 0.50, book(bid, ask), lim=LIM), "yes")
        out.append((o.route, o.price, round(o.net_ev_pct, 6), o.break_even))
    assert out[0] == out[1] == out[2] == ("maker", D("0.49"), round((0.50 - 0.49) / 0.49 * 100, 6), 0.49)
    o = side(E.route("T", 0.50, book("0.45", "0.55"), lim=LIM), "yes")
    assert o.net_ev_pct == pytest.approx((o.p_model - float(o.price + o.fee / o.contracts)) / float(o.price + o.fee / o.contracts) * 100)
    at_mid = E.route("T", 0.40, book("0.45", "0.55"), lim=LIM)             # fair value BELOW the bid: a wide spread earns nothing
    assert not side(at_mid, "yes").ok and "below the best bid" in " ".join(side(at_mid, "yes").reasons)


def test_maker_never_crosses_the_spread():
    o = side(E.route("T", 0.70, book("0.50", "0.53"), lim=LIM), "yes")     # fair-value bid would be 68c: capped one cent under the ask
    assert o.route == "maker" and o.price == D("0.52") and o.price <= D("0.53") - D("0.01")
    px, _ = E.maker_bid(0.70, D("0.50"), D("0.53"))
    assert px == D("0.52")


def test_no_maker_on_a_one_cent_spread_and_no_bid_into_an_empty_side():
    assert E.maker_bid(0.60, D("0.50"), D("0.51"))[0] is None
    assert "two-sided" in E.maker_bid(0.60, None, D("0.51"))[1]
    assert E.maker_bid(0.002, D("0.01"), D("0.05"))[0] is None


# ---------------------------------------------------------------- taker path
def test_taker_needs_two_and_a_half_percent_after_the_exact_taker_fee():
    b = book("0.49", "0.50")                                               # one-cent spread: taker is the only path
    be = float(fees.break_even_prob("0.50", 40))
    just_short = side(E.route("T", be * 1.024, b, lim=LIM), "yes")
    assert not just_short.ok and "2.5% minimum" in just_short.reasons[0]
    clears = side(E.route("T", be * 1.026, b, lim=LIM), "yes")
    assert clears.ok and clears.route == "taker" and clears.price == D("0.50")
    assert clears.fee == fees.order_fee("0.50", clears.contracts) and clears.net_ev_pct == pytest.approx(2.6, abs=0.15)
    assert clears.stake <= 20 + 1e-9


def test_taker_walks_the_book_and_stops_where_the_edge_runs_out():
    b = OrderBook("T", ((D("0.49"), D("5000")),), ((D("0.50"), D("120")), (D("0.42"), D("5000"))))      # yes asks: 120 @ 0.50, then 0.58
    lim = E.Limits(bankroll=10000, min_liquidity_usd=50)
    o = side(E.route("T", 0.56, b, lim=lim), "yes")
    assert o.ok and o.route == "taker" and o.contracts == 120 and o.price == D("0.50") and o.avg_price == D("0.50")


def test_taker_liquidity_is_measured_at_the_top_of_the_book():
    thin_top = OrderBook("T", ((D("0.49"), D("5000")),), ((D("0.50"), D("60")), (D("0.49"), D("5000"))))   # $30 at the best price, plenty behind
    o = side(E.route("T", 0.58, thin_top, lim=LIM), "yes")
    assert not o.ok and "offered near the best price" in " ".join(o.reasons)
    assert side(E.route("T", 0.58, book("0.49", "0.50", "200"), lim=LIM), "yes").ok          # $100 at the top


def test_maker_first_then_taker_then_no_bet():
    assert side(E.route("T", 0.60, book("0.50", "0.52"), lim=LIM), "yes").route == "maker"   # 2c spread: rest, do not pay the fee
    assert side(E.route("T", 0.60, book("0.51", "0.52"), lim=LIM), "yes").route == "taker"   # 1c spread: take
    nothing = E.route("T", 0.52, book("0.51", "0.52"), lim=LIM)
    assert not any(o.ok for o in nothing)
    no_side = E.route("T", 0.40, book("0.50", "0.52"), lim=LIM)[0]                           # fair 40% -> buy NO (fair 60%, bid 48 / ask 50)
    assert no_side.ok and no_side.side == "no" and no_side.route == "maker" and no_side.price == D("0.49")
    assert side(E.route("T", 0.60, book("0.50", "0.52"), lim=LIM, allow_maker=False), "yes").route == "taker"


def test_implausible_edge_and_risk_limits_still_apply():
    huge = side(E.route("T", 0.90, book("0.30", "0.40"), lim=LIM), "yes")
    assert not huge.ok and "implausibly large" in " ".join(huge.reasons)                     # a 2x "edge" is a mismatched player or line
    st = E.RiskState(1000, day_pnl=-60.0)
    assert "daily loss limit" in E.route("T", 0.60, book("0.50", "0.52"), lim=LIM, state=st)[0].reasons[0]
    st = E.RiskState(1000)
    st.add("G", "P", 30.0)
    capped = E.route("T", 0.60, book("0.50", "0.52"), lim=LIM, state=st, game="G", player="P")[0]
    assert not capped.ok


def test_protected_contract_gets_its_own_value_and_a_haircut():
    b = book("0.50", "0.54")
    std = side(E.route("T", 0.60, b, lim=LIM), "yes")
    prot = side(E.route("T", 0.60, b, lim=LIM, protected=True, protected_gap=0.02, protected_haircut=0.01), "yes")
    assert prot.p_model == pytest.approx(0.60 + 0.02 * 0.54 - 0.01) and prot.meta["protected"] and not std.meta["protected"]
    no = side(E.route("T", 0.60, b, lim=LIM, protected=True, protected_gap=0.02, protected_haircut=0.01), "no")
    assert no.p_model == pytest.approx(0.40 - 0.02 * (1 - 0.50) - 0.01)                      # the refund hurts the NO buyer


def test_consensus_uncertainty_lowers_the_bid_instead_of_being_ignored():
    b = book("0.05", "0.09")
    plain = side(E.route("T", 0.077, b, lim=LIM), "yes")
    assert plain.ok and plain.price == D("0.07")                                             # 0.7c over a 7c bid reads as +10%
    shaded = side(E.route("T", 0.077, b, lim=LIM, uncertainty=0.008), "yes")                 # the books' average is itself uncertain by 0.8c
    assert shaded.p_model == pytest.approx(0.069) and shaded.price == D("0.06")              # so the bid steps down a cent
    gone = side(E.route("T", 0.077, book("0.07", "0.09"), lim=LIM, uncertainty=0.008), "yes")
    assert not gone.ok                                                                       # and is not posted behind a 7c best bid
    both = E.route("T", 0.50, book("0.45", "0.55"), lim=LIM, uncertainty=0.01)
    assert side(both, "yes").p_model == pytest.approx(0.49) and side(both, "no").p_model == pytest.approx(0.49)   # off each side
