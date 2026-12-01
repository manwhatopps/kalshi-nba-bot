"""Fee-aware +EV engine for single contracts.

For one market and one model probability it answers: which side, at what price, how many contracts, through which
route (cross the spread as taker, or post a resting bid as maker), and is it worth doing at all after
 * the exact Kalshi fee for this series (fee type and multiplier differ by series),
 * the slippage of walking the order book for the size we would actually buy,
 * the lot-size guard (tiny orders pay extra through fee rounding),
 * liquidity, per-trade, per-game, per-player and daily-loss limits.

The same function is used by the backtest, the scan and the trading loop, so a number in a backtest report is the
number the live path would have computed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from decimal import Decimal

from ..kalshi import fees

TICK = Decimal("0.01")
ONE = Decimal("1")


@dataclass(frozen=True)
class Limits:
    bankroll: float = 1000.0
    kelly_fraction: float = 0.25
    max_trade_pct: float = 2.0
    max_game_pct: float = 5.0
    max_player_pct: float = 3.0
    max_daily_loss_pct: float = 6.0
    max_open_orders: int = 20
    min_ev_pct: float = 3.0
    max_ev_pct: float = 25.0            # larger "edges" are data errors until proven otherwise
    max_spread: float = 0.06            # a wider market has no usable price: no resting bids into it
    min_ev_pct_combo: float = 5.0
    min_taker_ev_pct: float = 2.5       # sharp-consensus router: cross the spread only for at least this, after the taker fee
    min_maker_ev_pct: float = 2.0       # sharp-consensus router: edge a resting bid must keep below fair value, after the maker fee
    min_liquidity_usd: float = 50.0
    min_contracts: int = 5
    maker_min_spread: float = 0.02
    maker_haircut: float = 0.015        # least a resting bid gives up to adverse selection; never less than its distance to the mid
    depth_window: float = 0.03          # liquidity is counted within three cents of the best price

    @classmethod
    def from_settings(cls, s, **kw) -> "Limits":
        return cls(bankroll=s.bankroll_usd, kelly_fraction=s.kelly_fraction, max_trade_pct=s.max_bankroll_per_trade_pct,
                   max_game_pct=s.max_exposure_per_game_pct, max_player_pct=s.max_exposure_per_player_pct,
                   max_daily_loss_pct=s.max_daily_loss_pct, max_open_orders=s.max_open_orders, min_ev_pct=s.min_net_ev_pct,
                   min_ev_pct_combo=s.min_net_ev_pct_combo, min_liquidity_usd=s.min_orderbook_liquidity_usd,
                   min_contracts=s.min_contracts, **{"max_ev_pct": getattr(s, "max_net_ev_pct", 25.0),
                                                   "max_spread": getattr(s, "max_spread_for_price", 0.06),
                                                   "min_taker_ev_pct": getattr(s, "min_taker_ev_pct", 2.5),
                                                   "min_maker_ev_pct": getattr(s, "min_maker_ev_pct", 2.0), **kw})


@dataclass
class RiskState:
    """Money already committed today. `room()` is how many more dollars one new position may risk."""
    bankroll: float
    day_pnl: float = 0.0
    open_risk: float = 0.0
    by_game: dict = field(default_factory=dict)
    by_player: dict = field(default_factory=dict)
    open_orders: int = 0

    def halted(self, lim: Limits) -> bool:
        return self.day_pnl <= -lim.max_daily_loss_pct / 100 * self.bankroll

    def room(self, lim: Limits, game: str, player: str) -> float:
        if self.halted(lim) or self.open_orders >= lim.max_open_orders:
            return 0.0
        b = self.bankroll
        day = lim.max_daily_loss_pct / 100 * b + min(self.day_pnl, 0.0) - self.open_risk    # worst case today stays inside the stop
        return max(0.0, min(lim.max_trade_pct / 100 * b, lim.max_game_pct / 100 * b - self.by_game.get(game, 0.0),
                            lim.max_player_pct / 100 * b - self.by_player.get(player, 0.0), day))

    def add(self, game: str, player: str, risk: float) -> None:
        self.open_risk += risk
        self.by_game[game] = self.by_game.get(game, 0.0) + risk
        self.by_player[player] = self.by_player.get(player, 0.0) + risk
        self.open_orders += 1

    def settle(self, risk: float, pnl: float) -> None:
        self.open_risk = max(0.0, self.open_risk - risk)
        self.day_pnl += pnl
        self.open_orders = max(0, self.open_orders - 1)


@dataclass
class Opportunity:
    ticker: str
    side: str                      # yes | no
    route: str                     # taker | maker
    price: Decimal                 # limit price to send
    avg_price: Decimal             # expected average fill price (taker: book VWAP)
    contracts: int
    fee: Decimal                   # total fee for the order
    p_model: float                 # model probability that this side wins
    p_eff: float                   # after the protected-contract refund and, for makers, the adverse-selection haircut
    break_even: float
    net_ev_pct: float
    ev_usd: float
    kelly: float                   # full-Kelly fraction of bankroll
    stake: float                   # dollars at risk, fee included
    spread: float | None
    depth_usd: float
    ok: bool
    reasons: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def vwap(levels, contracts) -> tuple[Decimal, Decimal, Decimal]:
    """Average price, contracts filled and worst price when buying `contracts` from ask levels (cheapest first)."""
    need, cost, got, worst = Decimal(str(contracts)), Decimal("0"), Decimal("0"), Decimal("0")
    for price, size in levels:
        take = min(size, need - got)
        if take <= 0:
            break
        cost += take * price
        got += take
        worst = price
    return (cost / got if got else Decimal("0")), got, worst


def depth_usd(levels, window: float = 0.03) -> float:
    if not levels:
        return 0.0
    best = levels[0][0]
    return float(sum(p * q for p, q in levels if p - best <= Decimal(str(window))))


def effective_prob(p_side: float, side: str, price: float, protected_gap: float = 0.0) -> float:
    """Win probability that gives the right EV for a PROTECTED contract. If the player leaves early without reaching the
    line (probability `protected_gap`) the contract is refunded at the pre-game price instead of settling NO: a YES
    buyer gets his price back, a NO buyer gets his price back instead of winning. A standard contract has gap 0."""
    if protected_gap <= 0:
        return p_side
    return p_side + protected_gap * price if side == "yes" else p_side - protected_gap * (1 - price)


@lru_cache(maxsize=4096)
def _min_lot(price: Decimal, fee_type: str, multiplier, role: str) -> int:
    return fees.min_contracts_for_fee_drag(price, fee_type=fee_type, multiplier=multiplier, role=role)


def _fee_kw(fee_type: str, multiplier, role: str) -> dict:
    return dict(fee_type=fee_type, multiplier=multiplier, role=role)


def _ev(p: float, price: Decimal, n: int, kw: dict) -> tuple[float, float, Decimal]:
    """(net EV per dollar at risk, break-even probability, total fee) for n contracts at `price`."""
    fee = fees.order_fee(price, n, **kw)
    be = float(fees.break_even_prob(price, n, **kw))
    return (p - be) / be, be, fee


def _size(p: float, price: Decimal, kw: dict, lim: Limits, room: float) -> tuple[int, float]:
    """Contracts from fractional Kelly on the fee-inclusive price, inside the risk room. Returns (contracts, full Kelly)."""
    be = float(fees.break_even_prob(price, 100, **kw))
    if p <= be or be >= 1:
        return 0, 0.0
    k = (p - be) / (1 - be)
    dollars = min(lim.bankroll * lim.kelly_fraction * k, room)
    return int(math.floor(dollars / be + 1e-9)), k


def evaluate_side(ticker: str, side: str, p_side: float, asks, bids, *, fee_type: str = "quadratic", multiplier=1, lim: Limits,
                  room: float, protected_gap: float = 0.0, min_ev_pct: float | None = None) -> Opportunity:
    """Best way to buy `side` of one market, or a rejected Opportunity that says why not."""
    need = (lim.min_ev_pct if min_ev_pct is None else min_ev_pct) / 100
    spread = float(asks[0][0] - bids[0][0]) if asks and bids else None
    depth = depth_usd(asks, lim.depth_window)
    cands = []

    if asks:                                                               # ---- taker: cross the spread
        kw = _fee_kw(fee_type, multiplier, "taker")
        top = asks[0][0]
        p_eff = effective_prob(p_side, side, float(top), protected_gap)
        n, k = _size(p_eff, top, kw, lim, room)
        n = min(n, int(sum(q for _, q in asks)))
        reasons = []
        while n > 0:                                                       # shrink until the average fill still clears the bar
            avg, got, worst = vwap(asks, n)
            ev, be, fee = _ev(effective_prob(p_side, side, float(avg), protected_gap), avg, n, kw)
            if ev >= need:
                break
            lo = [q for p_, q in asks if p_ < worst]
            n = min(n - 1, int(sum(lo))) if lo else 0
        if n <= 0:
            ev, be, fee = _ev(p_eff, top, max(lim.min_contracts, 1), kw)
            avg = worst = top
            reasons.append(f"net EV {ev * 100:.1f}% is under the {need * 100:.1f}% minimum" if ev < need else "no room left under the risk limits")
        floor = max(lim.min_contracts, _min_lot(worst, fee_type, str(multiplier), "taker")) if worst > 0 else lim.min_contracts
        if 0 < n < floor:
            reasons.append(f"{n} contracts is under the {floor}-contract minimum lot (fee rounding)")
        if depth < lim.min_liquidity_usd:
            reasons.append(f"only ${depth:.0f} offered near the best price (minimum ${lim.min_liquidity_usd:.0f})")
        p_e = effective_prob(p_side, side, float(avg), protected_gap)
        stake = float(avg * n + fee) if n > 0 else 0.0
        cands.append(Opportunity(ticker, side, "taker", worst, avg, max(n, 0), fee if n > 0 else Decimal("0"), p_side, p_e, be, ev * 100,
                                 ev * stake, k, stake, spread, depth, not reasons, reasons))

    if bids and asks and spread is not None and lim.maker_min_spread - 1e-9 <= spread <= lim.max_spread + 1e-9:   # ---- maker: improve the bid by a tick
        kw = _fee_kw(fee_type, multiplier, "maker")
        px = bids[0][0] + TICK
        if px < asks[0][0]:
            # A resting bid is filled more often when it is wrong. Measured on Kalshi props, that adverse selection eats
            # the whole saving against the mid price, so a bid below the mid earns nothing by itself: only a
            # probability that is genuinely above the mid leaves an edge.
            mid = (bids[0][0] + asks[0][0]) / 2
            p_eff = effective_prob(p_side, side, float(px), protected_gap) - max(lim.maker_haircut, float(mid - px))
            n, k = _size(p_eff, px, kw, lim, room)
            reasons = []
            ev, be, fee = _ev(p_eff, px, max(n, lim.min_contracts, 1), kw)
            if ev < need:
                reasons.append(f"resting bid net EV {ev * 100:.1f}% is under the {need * 100:.1f}% minimum")
            elif n < lim.min_contracts:
                reasons.append(f"{n} contracts is under the {lim.min_contracts}-contract minimum lot")
            fee = fees.order_fee(px, n, **kw) if n > 0 else Decimal("0")
            stake = float(px * n + fee) if n > 0 else 0.0
            cands.append(Opportunity(ticker, side, "maker", px, px, max(n, 0), fee, p_side, p_eff, be, ev * 100, ev * stake, k, stake,
                                     spread, depth, not reasons, reasons))

    if not cands:
        return Opportunity(ticker, side, "taker", Decimal("0"), Decimal("0"), 0, Decimal("0"), p_side, p_side, 1.0, -100.0, 0.0, 0.0, 0.0,
                           spread, depth, False, ["nothing offered on this side"])
    for c in cands:
        if c.ok and c.net_ev_pct > lim.max_ev_pct:
            c.ok = False
            c.reasons.append(f"net EV {c.net_ev_pct:.0f}% is implausibly large (over {lim.max_ev_pct:.0f}%): treated as a data error, not an edge")
    good = [c for c in cands if c.ok]
    return max(good or cands, key=lambda c: c.net_ev_pct)                 # the route with the higher net EV


def evaluate(ticker: str, p_yes: float, book, *, fee_type: str = "quadratic", multiplier=1, lim: Limits, state: RiskState | None = None,
             game: str = "", player: str = "", protected: bool = False, protected_gap: float = 0.0, meta: dict | None = None) -> list[Opportunity]:
    """Both sides of one market, best first. `book` is a client.OrderBook. `protected_gap` is ignored unless the market
    is a protected contract, so the two classes can never be priced with each other's rule."""
    state = state or RiskState(lim.bankroll)
    room = state.room(lim, game, player)
    gap = protected_gap if protected else 0.0
    out = []
    for side, p in (("yes", p_yes), ("no", 1 - p_yes)):
        o = evaluate_side(ticker, side, p, book.asks(side), book.bids(side), fee_type=fee_type, multiplier=multiplier, lim=lim,
                          room=room, protected_gap=gap)
        if room <= 0 and not state.halted(lim):
            o.ok, o.reasons = False, o.reasons + ["exposure limit reached for this game, player or day"]
        if state.halted(lim):
            o.ok, o.reasons = False, ["daily loss limit reached: no new positions today"]
        o.meta = dict(meta or {}, game=game, player=player, protected=protected)
        out.append(o)
    return sorted(out, key=lambda o: (o.ok, o.net_ev_pct), reverse=True)


def max_price_for_ev(p: float, min_ev_pct: float, contracts: int = 100, *, fee_type: str = "quadratic", multiplier=1, role: str = "taker",
                     tick: Decimal = Decimal("0.001")) -> Decimal:
    """Highest price (on `tick`) at which buying still returns at least `min_ev_pct` per dollar at risk after the fee.
    Used as the walk-away price for combo quotes: a quote above it is not accepted."""
    kw = _fee_kw(fee_type, multiplier, role)
    lo, hi = 0, int(ONE / tick) - 1                                         # price = k * tick
    while lo < hi:
        mid = (lo + hi + 1) // 2
        ev, _, _ = _ev(p, mid * tick, contracts, kw)
        lo, hi = (mid, hi) if ev >= min_ev_pct / 100 else (lo, mid - 1)
    return lo * tick


# ====================================================================================================================
# Sharp-consensus router: fair value comes from sportsbooks, not from Kalshi's own price
# ====================================================================================================================
def maker_bid(p_fair: float, best_bid: Decimal | None, best_ask: Decimal | None, *, fee_type: str = "quadratic", multiplier=1,
              min_ev_pct: float = 2.0, min_spread: float = 0.02, contracts: int = 100) -> tuple[Decimal | None, str]:
    """The highest price worth resting at for a side whose fair probability is `p_fair`, or (None, why not).

    Edge is measured only as  p_fair - (bid + maker fee)  and must be at least `min_ev_pct` of the money at risk. The
    distance between the bid and the ask is never counted: a bid is worth posting because it is below FAIR VALUE, not
    because it is below the offer. The bid never crosses (at most one cent under the best ask), and it is not posted
    behind the queue (below the current best bid), where it would only fill after the market has moved against it."""
    if best_ask is None or best_bid is None:
        return None, "no two-sided market to rest in"
    if float(best_ask - best_bid) < min_spread - 1e-9:
        return None, f"spread is under {min_spread * 100:.0f}c: nothing to gain by resting"
    px = max_price_for_ev(p_fair, min_ev_pct, contracts, fee_type=fee_type, multiplier=multiplier, role="maker", tick=TICK)
    px = min(px, best_ask - TICK)                                          # never cross the spread
    if px <= 0:
        return None, "fair value is too low to leave the required edge at any price"
    if px < best_bid:
        return None, (f"fair-value bid {float(px) * 100:.0f}c is below the best bid {float(best_bid) * 100:.0f}c: "
                      f"the market already pays more than this is worth")
    return px, ""


def route_side(ticker: str, side: str, p_fair: float, asks, bids, *, fee_type: str = "quadratic", multiplier=1, lim: Limits,
               room: float, allow_maker: bool = True) -> Opportunity:
    """Maker first, taker second, for one side priced at the sharp fair probability `p_fair`.

    Path B (maker): on a spread of 2c or more, rest at `maker_bid`. Chosen whenever it is available: it pays no (or a
                    quarter) fee and never pays the spread.
    Path A (taker): otherwise cross the spread, but only if the book-walked average price still returns
                    `min_taker_ev_pct` after the exact taker fee and the best price level holds `min_liquidity_usd`."""
    spread = float(asks[0][0] - bids[0][0]) if asks and bids else None
    best_ask, best_bid = (asks[0][0] if asks else None), (bids[0][0] if bids else None)
    top = float(asks[0][0] * asks[0][1]) if asks else 0.0
    taker = maker = None

    if asks:                                                               # ---- Path A
        t_lim = replace(lim, maker_min_spread=9.0, min_ev_pct=lim.min_taker_ev_pct, depth_window=0.0)   # top of book only
        taker = evaluate_side(ticker, side, p_fair, asks, bids, fee_type=fee_type, multiplier=multiplier, lim=t_lim, room=room)

    if allow_maker:                                                        # ---- Path B
        px, why = maker_bid(p_fair, best_bid, best_ask, fee_type=fee_type, multiplier=multiplier, min_ev_pct=lim.min_maker_ev_pct,
                            min_spread=lim.maker_min_spread)
        if px is not None:
            kw = _fee_kw(fee_type, multiplier, "maker")
            n, k = _size(p_fair, px, kw, lim, room)
            ev, be, _ = _ev(p_fair, px, max(n, lim.min_contracts, 1), kw)
            fee = fees.order_fee(px, n, **kw) if n > 0 else Decimal("0")
            reasons = []
            if n < lim.min_contracts:
                reasons.append("no room left under the risk limits" if room <= 0 else f"{n} contracts is under the {lim.min_contracts}-contract minimum lot")
            if ev * 100 > lim.max_ev_pct:
                reasons.append(f"net EV {ev * 100:.0f}% is implausibly large (over {lim.max_ev_pct:.0f}%): check the player and line match")
            stake = float(px * n + fee) if n > 0 else 0.0
            maker = Opportunity(ticker, side, "maker", px, px, max(n, 0), fee, p_fair, p_fair, be, ev * 100, ev * stake, k, stake, spread,
                                top, not reasons, reasons)
        else:
            maker = Opportunity(ticker, side, "maker", Decimal("0"), Decimal("0"), 0, Decimal("0"), p_fair, p_fair, 1.0, -100.0, 0.0, 0.0, 0.0,
                                spread, top, False, [why])

    if maker is not None and maker.ok:
        return maker                                                       # maker first
    if taker is not None and taker.ok:
        return taker
    cands = [c for c in (taker, maker) if c is not None]
    if not cands:
        return Opportunity(ticker, side, "taker", Decimal("0"), Decimal("0"), 0, Decimal("0"), p_fair, p_fair, 1.0, -100.0, 0.0, 0.0, 0.0,
                           spread, 0.0, False, ["nothing offered on this side"])
    best = max(cands, key=lambda c: c.net_ev_pct)
    if taker is not None and maker is not None and best is taker and maker.reasons:
        best.reasons = best.reasons + ["resting: " + maker.reasons[0]]
    return best


def route(ticker: str, p_fair_yes: float, book, *, fee_type: str = "quadratic", multiplier=1, lim: Limits, state: RiskState | None = None,
          game: str = "", player: str = "", protected: bool = False, protected_gap: float = 0.0, protected_haircut: float = 0.0,
          allow_maker: bool = True, uncertainty: float = 0.0, meta: dict | None = None) -> list[Opportunity]:
    """Both sides of one market against a sharp fair probability, best first.

    `uncertainty` (a probability, e.g. the consensus's standard error) is taken off whichever side is being bought, so
    an edge smaller than the books' own disagreement is not acted on.

    For a PROTECTED contract (only when the caller allows them) the standard-rules fair value is first converted to what
    the protected contract is worth (it refunds the price when the player leaves early short of the line), and then
    `protected_haircut` is shaved off whichever side is being bought, because that conversion is an estimate."""
    state = state or RiskState(lim.bankroll)
    room = state.room(lim, game, player)
    out = []
    for side, p in (("yes", p_fair_yes), ("no", 1 - p_fair_yes)):
        asks, bids = book.asks(side), book.bids(side)
        if protected:
            ref = float(asks[0][0]) if asks else (float(bids[0][0]) if bids else p)
            p = effective_prob(p, side, ref, protected_gap) - protected_haircut
        p -= uncertainty
        o = route_side(ticker, side, min(max(p, 1e-4), 1 - 1e-4), asks, bids, fee_type=fee_type, multiplier=multiplier, lim=lim, room=room,
                       allow_maker=allow_maker)
        if state.halted(lim):
            o.ok, o.reasons = False, ["daily loss limit reached: no new positions today"]
        elif room <= 0 and o.ok:
            o.ok, o.reasons = False, ["exposure limit reached for this game, player or day"]
        o.meta = dict(meta or {}, game=game, player=player, protected=protected)
        out.append(o)
    return sorted(out, key=lambda o: (o.ok, o.net_ev_pct), reverse=True)
