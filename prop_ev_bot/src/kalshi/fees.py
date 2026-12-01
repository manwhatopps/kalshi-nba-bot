"""Kalshi trading fees, exactly, in Decimal.

Fee model (series `fee_type` and `fee_multiplier`, from GET /series/{ticker}):
    taker                               M x 0.07   x C x P x (1 - P)
    maker, quadratic                    0
    maker, quadratic_with_maker_fees    M x 0.0175 x C x P x (1 - P)      (0.25 of the taker rate)
    maker, quadratic_with_combo_maker_fees   M x 0.035 x C x P x (1 - P)  (0.5 of the taker rate)
    flat                                a per-contract amount from Kalshi's specific-fees table; it is not in the API,
                                        so it must be supplied, otherwise the market is skipped
There is no settlement fee: a winning contract pays $1.00.

Rounding (docs.kalshi.com/getting_started/fee_rounding): the model fee is rounded UP to $0.000001, then the fill's
balance change is rounded so the balance stays on the member's grid: $0.0001 (one centicent) for direct members,
$0.01 for accounts cleared through a broker. For a buy that means the total debit, price x contracts + fee, is rounded
up to the grid, and the difference is charged as a rounding fee. Over several fills of one order the rounding is
rebated so the order pays what a single fill would have; `order_fee` is therefore computed on the whole order.
"""
from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

TAKER_RATE = Decimal("0.07")
MAKER_SHARE = {"quadratic": Decimal("0"), "quadratic_with_maker_fees": Decimal("0.25"), "quadratic_with_combo_maker_fees": Decimal("0.5")}
SIX_DP = Decimal("0.000001")
CENTICENT = Decimal("0.0001")
CENT = Decimal("0.01")
FEE_TYPES = ("quadratic", "quadratic_with_maker_fees", "quadratic_with_combo_maker_fees", "flat")


def D(x) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(str(x))


def ceil_to(x: Decimal, step: Decimal) -> Decimal:
    return (x / step).to_integral_value(rounding=ROUND_CEILING) * step


def floor_to(x: Decimal, step: Decimal) -> Decimal:
    return (x / step).to_integral_value(rounding=ROUND_FLOOR) * step


def model_fee(price, contracts, fee_type: str = "quadratic", multiplier=1, role: str = "taker", flat_per_contract=None) -> Decimal:
    """The fee before any rounding."""
    p, c, m = D(price), D(contracts), D(multiplier)
    if not (Decimal("0") < p < Decimal("1")):
        raise ValueError(f"price must be strictly between 0 and 1 dollars, got {p}")
    if c <= 0:
        raise ValueError("contracts must be positive")
    if fee_type not in FEE_TYPES:
        raise ValueError(f"unknown fee_type {fee_type!r}")
    if fee_type == "flat":
        if flat_per_contract is None:
            raise ValueError("flat-fee series: supply flat_per_contract from Kalshi's fee schedule")
        return D(flat_per_contract) * c
    rate = TAKER_RATE if role == "taker" else TAKER_RATE * MAKER_SHARE[fee_type]
    return m * rate * c * p * (1 - p)


def trade_fee(price, contracts, fee_type: str = "quadratic", multiplier=1, role: str = "taker", flat_per_contract=None) -> Decimal:
    """The fee from the fee model, rounded up to $0.000001 as the exchange records it."""
    return ceil_to(model_fee(price, contracts, fee_type, multiplier, role, flat_per_contract), SIX_DP)


def order_fee(price, contracts, fee_type: str = "quadratic", multiplier=1, role: str = "taker", precision=CENTICENT, flat_per_contract=None) -> Decimal:
    """Everything a BUY order pays on top of price x contracts: the trade fee plus the rounding that puts the debit
    on the balance grid. Zero-fee orders (makers on plain quadratic series) pay nothing."""
    p, c = D(price), D(contracts)
    fee = trade_fee(p, c, fee_type, multiplier, role, flat_per_contract)
    if fee == 0:
        return Decimal("0")
    debit = ceil_to(p * c + fee, D(precision))           # the balance moves by a whole grid step
    return debit - p * c


def fee_per_contract(price, contracts, **kw) -> Decimal:
    return order_fee(price, contracts, **kw) / D(contracts)


def break_even_prob(price, contracts, **kw) -> Decimal:
    """Chance of winning at which the bet is worth exactly nothing: (P x C + fee) / C."""
    p, c = D(price), D(contracts)
    return (p * c + order_fee(p, c, **kw)) / c


def net_ev_per_contract(prob, price, contracts, **kw) -> Decimal:
    """prob x (1 - P - fee) - (1 - prob) x (P + fee), per contract, in dollars."""
    q, p, f = D(prob), D(price), fee_per_contract(price, contracts, **kw)
    return q * (1 - p - f) - (1 - q) * (p + f)


def net_ev_pct(prob, price, contracts, **kw) -> Decimal:
    """Expected profit per dollar put at risk (price plus fee)."""
    p, f = D(price), fee_per_contract(price, contracts, **kw)
    return net_ev_per_contract(prob, price, contracts, **kw) / (p + f)


def effective_fee_pct(price, contracts, **kw) -> Decimal:
    """Fee as a share of the money spent: this is what the lot-size guard watches."""
    p, c = D(price), D(contracts)
    return order_fee(p, c, **kw) / (p * c)


def min_contracts_for_fee_drag(price, max_extra_pct=Decimal("0.10"), cap: int = 200, **kw) -> int:
    """Smallest order whose rounding adds no more than `max_extra_pct` to the un-rounded fee."""
    p = D(price)
    for c in range(1, cap + 1):
        raw = model_fee(p, c, **{k: v for k, v in kw.items() if k != "precision"})
        if raw == 0 or order_fee(p, c, **kw) <= raw * (1 + D(max_extra_pct)):
            return c
    return cap
