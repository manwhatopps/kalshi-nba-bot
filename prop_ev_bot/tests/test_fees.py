from decimal import Decimal as D

import pytest

from src.kalshi import fees as F


def test_taker_fee_matches_kalshis_formula_and_rounds_up():
    # 100 contracts at 50c: 0.07 x 100 x 0.5 x 0.5 = $1.75 exactly
    assert F.order_fee("0.50", 100) == D("1.75")
    # 1 contract at 50c: 0.0175 exactly, already on the centicent grid
    assert F.order_fee("0.50", 1) == D("0.0175")
    # 3 contracts at 33c: 0.07 x 3 x 0.33 x 0.67 = 0.046431 -> debit 0.99 + 0.046431 = 1.036431 -> rounded up to 1.0365
    assert F.model_fee("0.33", 3) == D("0.046431")
    assert F.order_fee("0.33", 3) == D("0.0465")


def test_the_documented_broker_cleared_example():
    # docs.kalshi.com fee_rounding: a buy of $0.055 with model fee $0.00363825 on a 1-cent balance grid costs $0.06 in all
    assert F.ceil_to(D("0.00363825"), F.SIX_DP) == D("0.003639")
    assert F.ceil_to(D("0.055") + D("0.003639"), F.CENT) == D("0.06")


def test_maker_fees_by_series_type():
    assert F.order_fee("0.40", 50, fee_type="quadratic", role="maker") == 0
    assert F.order_fee("0.40", 50, fee_type="quadratic_with_maker_fees", role="maker") == D("0.21")          # 0.0175 x 50 x 0.24
    assert F.order_fee("0.40", 50, fee_type="quadratic_with_combo_maker_fees", role="maker") == D("0.42")    # half the taker fee
    assert F.order_fee("0.40", 50, fee_type="quadratic_with_combo_maker_fees", role="taker") == D("0.84")
    assert F.order_fee("0.40", 50, multiplier=2) == D("1.68")
    with pytest.raises(ValueError):
        F.order_fee("0.40", 50, fee_type="flat")                       # the flat amount is not in the API: never guess it
    assert F.order_fee("0.40", 50, fee_type="flat", flat_per_contract="0.02") == D("1.00")


def test_break_even_and_net_ev_include_the_fee():
    be = F.break_even_prob("0.50", 100)
    assert be == D("0.5175")
    assert F.net_ev_per_contract(be, "0.50", 100) == 0                 # at break-even the bet is worth nothing
    assert F.net_ev_per_contract("0.60", "0.50", 100) == D("0.0825")   # 0.6 x 0.4825 - 0.4 x 0.5175
    assert F.net_ev_pct("0.60", "0.50", 100) == D("0.0825") / D("0.5175")


def test_small_lots_pay_a_bigger_share_and_cheap_combos_pay_the_most():
    one, many = F.effective_fee_pct("0.07", 1), F.effective_fee_pct("0.07", 100)
    assert one > many                                                  # rounding up bites a single contract
    assert F.effective_fee_pct("0.10", 100) > F.effective_fee_pct("0.50", 100) > F.effective_fee_pct("0.90", 100)
    # direct members sit on a one-centicent grid, where even one contract rounds by about 1%; accounts cleared through a
    # broker sit on a one-cent grid, where a single cheap contract pays more than double the model fee
    assert F.min_contracts_for_fee_drag("0.07") == 1
    assert F.min_contracts_for_fee_drag("0.07", precision=F.CENT) == 2
    assert F.order_fee("0.07", 1, precision=F.CENT) == D("0.01") and F.model_fee("0.07", 1) == D("0.004557")
    for bad in ("0", "1", "1.2"):
        with pytest.raises(ValueError):
            F.model_fee(bad, 1)
