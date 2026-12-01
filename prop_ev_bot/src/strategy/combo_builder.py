"""Build same-game and cross-game combos and put a walk-away price on each.

A combo is only worth requesting a quote on when its true joint probability (legs combined with their measured
correlation, not multiplied as if independent) is high enough that some realistic quote could still leave the required
edge after the fee. For each candidate this module returns that joint probability and the highest price worth paying:
`max_fair_price`. The RFQ engine accepts a maker's quote only at or below it.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from decimal import Decimal

import numpy as np

from ..models.correlation import CorrelationModel, Leg, joint_prob
from . import ev_engine as E

COMBO_TICK = Decimal("0.001")          # combo quotes move in tenths of a cent between 1c and 99c


@dataclass
class Combo:
    legs: list[Leg]
    joint_p: float                     # probability every leg hits, with correlation
    indep_p: float                     # the same legs multiplied as if independent
    lift: float                        # joint_p / indep_p: above 1 means the legs help each other
    reference_price: float | None      # product of the legs' own ask prices: what independent pricing would charge
    max_fair_price: Decimal            # walk-away price: never accept a quote above this
    contracts: int = 0
    stake: float = 0.0
    games: tuple = ()
    notes: list = field(default_factory=list)

    @property
    def label(self) -> str:
        return " + ".join(l.label or f"{l.player_id} {l.stat} {l.side}" for l in self.legs)


def legal(legs: list[Leg], max_legs: int = 4, max_per_game: int = 3) -> tuple[bool, str]:
    """Kalshi's combo rules that can be checked before asking: no market twice, one leg per event (a series in a
    game), nothing contradictory on the same player and stat. The exchange has the final say when the market is created."""
    if not 2 <= len(legs) <= max_legs:
        return False, f"a combo needs 2 to {max_legs} legs"
    if len({l.ticker for l in legs if l.ticker}) < sum(1 for l in legs if l.ticker):
        return False, "duplicated_legs: the same market appears twice"
    ev = [l.event_ticker for l in legs if l.event_ticker]
    if len(set(ev)) < len(ev):
        return False, "one leg per event: two legs come from the same series in the same game"
    seen = {}
    for l in legs:
        k = (l.game_id, l.player_id, l.stat)
        if k in seen:
            return False, "conflicting_leg_outcomes: two legs on the same player and stat"
        seen[k] = l.side
    per = {}
    for l in legs:
        per[l.game_id] = per.get(l.game_id, 0) + 1
    if max(per.values()) > max_per_game:
        return False, f"more than {max_per_game} legs from one game"
    return True, ""


def price_combo(legs: list[Leg], corr: CorrelationModel | None, lim: E.Limits, *, fee_type: str = "quadratic", multiplier=1,
                state: E.RiskState | None = None) -> Combo:
    probs = [l.prob for l in legs]
    R = corr.matrix(legs) if corr is not None else None
    jp = joint_prob(probs, R)
    ip = float(np.prod(probs))
    ref = float(np.prod([l.price for l in legs])) if all(l.price for l in legs) else None
    fair = E.max_price_for_ev(jp, lim.min_ev_pct_combo, fee_type=fee_type, multiplier=multiplier, tick=COMBO_TICK)
    games = tuple(sorted({l.game_id for l in legs}))
    c = Combo(legs, jp, ip, jp / ip if ip > 0 else 1.0, ref, fair, games=games)
    if fair <= 0:
        c.notes.append("joint probability too small to price")
        return c
    state = state or E.RiskState(lim.bankroll)
    room = min([state.room(lim, g, f"combo:{'|'.join(games)}") for g in games])
    be = float(fair)                                                         # size at the walk-away price: the most we could pay
    kelly = max(0.0, (jp - be) / (1 - be)) if be < 1 else 0.0
    dollars = min(lim.bankroll * lim.kelly_fraction * kelly, room)
    c.contracts = int(math.floor(dollars / be)) if be > 0 else 0
    c.stake = c.contracts * be
    if c.contracts < lim.min_contracts:
        c.notes.append(f"stake too small for the {lim.min_contracts}-contract minimum")
    return c


def build(legs: list[Leg], corr: CorrelationModel | None, lim: E.Limits, *, sizes=(2, 3), top: int = 10, pool: int = 24,
          fee_type: str = "quadratic", multiplier=1, state: E.RiskState | None = None, min_lift: float = 1.0) -> list[Combo]:
    """Rank legal combos from the strongest single legs. Only combos whose legs help each other (lift >= min_lift) are
    kept: with independent or opposing legs a maker's quote, which starts from the product of leg prices plus a margin,
    cannot be under fair value."""
    pool_legs = sorted(legs, key=lambda l: (l.prob - (l.price or l.prob)), reverse=True)[:pool]
    out = []
    for n in sizes:
        for cand in itertools.combinations(pool_legs, n):
            ok, _ = legal(list(cand))
            if not ok:
                continue
            c = price_combo(list(cand), corr, lim, fee_type=fee_type, multiplier=multiplier, state=state)
            if c.lift >= min_lift and c.max_fair_price > 0:
                out.append(c)
    key = lambda c: (c.joint_p / c.reference_price) if c.reference_price else c.lift
    return sorted(out, key=key, reverse=True)[:top]


def judge_quote(joint_p: float, quote_price, lim: E.Limits, *, contracts: int = 100, fee_type: str = "quadratic", multiplier=1) -> dict:
    """Is a maker's combo quote worth taking? Net EV is measured against the joint fair probability after Kalshi's taker
    fee on the combo market, exactly as for a single contract."""
    px = Decimal(str(quote_price))
    if not (0 < px < 1):
        return dict(accept=False, net_ev_pct=-100.0, break_even=1.0, reason="not a valid price")
    ev, be, fee = E._ev(joint_p, px, contracts, E._fee_kw(fee_type, multiplier, "taker"))
    ok = ev * 100 >= lim.min_ev_pct_combo
    return dict(accept=bool(ok), net_ev_pct=ev * 100, break_even=be, fee=fee,
                reason="" if ok else f"net EV {ev * 100:.1f}% is under the {lim.min_ev_pct_combo:.1f}% combo minimum")


def sharp_combos(legs: list[Leg], corr: CorrelationModel | None, lim: E.Limits, **kw) -> list[Combo]:
    """Combos whose leg probabilities are sportsbook-consensus fair values (each leg's `prob`), joined with the measured
    box-score correlations through the Gaussian copula. The copula keeps every marginal exactly as the books price it."""
    return build([l for l in legs if 0 < l.prob < 1], corr, lim, sizes=kw.pop("sizes", (2, 3)), **kw)
