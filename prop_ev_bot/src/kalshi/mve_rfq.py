"""Combos on Kalshi: multivariate event (MVE) markets traded by request-for-quote.

Flow, as documented by Kalshi (checked 2026-12-01):
  1. POST /multivariate_event_collections/{collection_ticker}  body {"selected_markets": [{market_ticker, event_ticker, side}]}
     -> the combo market's ticker (the same legs always return the same market);
  2. POST /communications/rfqs  body {market_ticker, contracts_fp | target_cost_dollars, rest_remainder}  -> rfq id;
  3. makers answer with quotes (yes_bid_dollars, no_bid_dollars); they arrive on GET /communications/quotes?rfq_id=...
     and on the `communications` WebSocket channel;
  4. PUT /communications/rfqs/{rfq_id}/quotes/{quote_id}/accept  body {"accepted_side": "yes" | "no"}; the maker then has
     3 seconds to confirm (combos are high-volatility markets) and the trade executes 1 second later.

The rule this module enforces: a quote is accepted only if what we would pay is at or below `max_fair_price`.
Otherwise nothing is accepted and the RFQ is left to expire.

One thing the documentation leaves open is how a quote's two prices map to what the requester pays. Kalshi describes them
as the maker's bids ("Bid price for YES contracts"), which means buying YES costs 1 - no_bid and is done by accepting the
maker's NO bid. Because a wrong reading would buy the opposite side, this module (a) checks the price under BOTH
readings and uses the worse one, (b) infers the reading from the quote's own size fields when they are present, and
(c) verifies the side of the resulting position, halting combo trading if it is not the side intended.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from decimal import Decimal

from .client import KalshiClient, KalshiError, SafetyError, dec

ONE = Decimal("1")
CONVENTIONS = ("maker_bid", "requester_side")


@dataclass
class RfqResult:
    status: str                          # accepted | rejected_price | no_quotes | dry_run | not_created | halted | wrong_side | error
    market_ticker: str = ""
    rfq_id: str = ""
    quote_id: str = ""
    price: Decimal | None = None         # what we pay per YES contract for the best quote seen
    max_fair_price: Decimal | None = None
    contracts: int = 0
    accepted_side: str = ""
    quotes_seen: int = 0
    detail: str = ""
    log: list = field(default_factory=list)


def quote_cost(q: dict, convention: str = "maker_bid") -> tuple[Decimal | None, str, str]:
    """(worst-case price to BUY YES from this quote, the accepted_side to send, the convention used).

    maker_bid:      the two prices are the maker's bids. Buying YES = hitting his NO bid: cost 1 - no_bid, side "no".
    requester_side: the two prices are what the requester pays per side. Buying YES costs yes_bid, side "yes".
    The price returned is the larger of the two readings, so a quote passes only if it is acceptable either way.
    When the quote states how many YES contracts a target cost buys, that fixes the reading and overrides the default."""
    yes, no = dec(q.get("yes_bid_dollars"), Decimal("0")), dec(q.get("no_bid_dollars"), Decimal("0"))
    if yes <= 0 or no <= 0 or yes >= 1 or no >= 1:
        return None, "", convention                    # one side declined: there is no reading under which both prices exist
    as_bid, as_price = ONE - no, yes
    target, n_yes = dec(q.get("rfq_target_cost_dollars")), dec(q.get("yes_contracts_fp"))
    if target and n_yes and n_yes > 0 and as_bid != as_price:
        implied = target / n_yes
        convention = "maker_bid" if abs(implied - as_bid) <= abs(implied - as_price) else "requester_side"
    return max(as_bid, as_price), ("no" if convention == "maker_bid" else "yes"), convention


class ComboTrader:
    def __init__(self, client: KalshiClient, *, convention: str = "maker_bid", wait_s: float = 8.0, poll_s: float = 0.5,
                 on_reject: str = "expire", sleep=asyncio.sleep, clock=time.monotonic):
        if convention not in CONVENTIONS:
            raise ValueError(f"convention must be one of {CONVENTIONS}")
        if on_reject not in ("expire", "delete"):
            raise ValueError("on_reject must be 'expire' or 'delete'")
        self.c, self.convention, self.wait_s, self.poll_s, self.on_reject = client, convention, wait_s, poll_s, on_reject
        self._sleep, self._clock = sleep, clock
        self.halted = ""                                   # set when a fill lands on the wrong side: no more combos this run

    # ---- discovery (no key needed) -----------------------------------------------------------------------------------
    async def collections(self, status: str = "open") -> list[dict]:
        return await self.c.paginate("/multivariate_event_collections", "multivariate_contracts", {"status": status, "limit": 200})

    @staticmethod
    def pick_collection(collections: list[dict], legs: list[dict]) -> dict | None:
        """The collection that allows every leg's event and this many legs."""
        events = {l["event_ticker"] for l in legs}
        for col in collections:
            allowed = set(col.get("associated_event_tickers") or [])
            lo, hi = int(col.get("size_min") or 2), int(col.get("size_max") or 99)
            if events <= allowed and lo <= len(legs) <= hi:
                return col
        return None

    # ---- the four calls ----------------------------------------------------------------------------------------------
    async def create_market(self, collection_ticker: str, legs: list[dict]) -> str:
        body = {"selected_markets": [{"market_ticker": l["market_ticker"], "event_ticker": l["event_ticker"], "side": l.get("side", "yes")} for l in legs]}
        d = await self.c.request("POST", f"/multivariate_event_collections/{collection_ticker}", json_body=body, auth=True, write=True)
        t = d.get("market_ticker") or (d.get("market") or {}).get("ticker")
        if not t:
            raise KalshiError(500, "no_market_ticker", "combo market was created but the response carried no ticker")
        return t

    async def create_rfq(self, market_ticker: str, contracts: int | None = None, target_cost=None) -> str:
        if (contracts is None) == (target_cost is None):
            raise ValueError("give exactly one of contracts or target_cost")
        body = {"market_ticker": market_ticker, "rest_remainder": False}
        if contracts is not None:
            body["contracts_fp"] = f"{Decimal(contracts):.2f}"
        else:
            body["target_cost_dollars"] = f"{Decimal(str(target_cost)):.2f}"
        d = await self.c.request("POST", "/communications/rfqs", json_body=body, auth=True, write=True)
        return d.get("id") or d.get("rfq_id") or (d.get("rfq") or {}).get("id") or ""

    async def quotes(self, rfq_id: str) -> list[dict]:
        d = await self.c.request("GET", "/communications/quotes", params={"rfq_id": rfq_id}, auth=True)
        return [q for q in d.get("quotes") or [] if str(q.get("status", "open")).lower() == "open"]

    async def accept(self, rfq_id: str, quote_id: str, side: str) -> dict:
        return await self.c.request("PUT", f"/communications/rfqs/{rfq_id}/quotes/{quote_id}/accept", json_body={"accepted_side": side},
                                    auth=True, write=True)

    async def delete_rfq(self, rfq_id: str) -> None:
        try:
            await self.c.request("DELETE", f"/communications/rfqs/{rfq_id}", auth=True, write=True)
        except (KalshiError, SafetyError):
            pass

    async def position_side(self, market_ticker: str) -> str:
        """'yes', 'no' or '' for the position now held in the combo market."""
        d = await self.c.request("GET", "/portfolio/positions", params={"ticker": market_ticker}, auth=True)
        for p in d.get("market_positions") or []:
            if p.get("ticker") == market_ticker:
                n = dec(p.get("position_fp"), Decimal("0"))
                return "yes" if n > 0 else "no" if n < 0 else ""
        return ""

    # ---- the decision ------------------------------------------------------------------------------------------------
    async def execute(self, collection_ticker: str, legs: list[dict], contracts: int, max_fair_price, *, dry_run: bool = False,
                      verify: bool = True) -> RfqResult:
        """Create the combo, ask for quotes, and accept the best one only if its price is at or below `max_fair_price`."""
        fair = Decimal(str(max_fair_price))
        res = RfqResult("dry_run", max_fair_price=fair, contracts=int(contracts))
        if self.halted:
            return RfqResult("halted", max_fair_price=fair, detail=self.halted)
        if contracts <= 0 or fair <= 0:
            return RfqResult("not_created", max_fair_price=fair, detail="nothing to request: zero size or zero walk-away price")
        if dry_run:
            res.detail = f"would request {contracts} contracts on {len(legs)} legs and accept at or below ${fair}"
            return res
        try:
            res.market_ticker = await self.create_market(collection_ticker, legs)
            res.rfq_id = await self.create_rfq(res.market_ticker, contracts=contracts)
        except SafetyError as e:
            return RfqResult("not_created", max_fair_price=fair, detail=str(e))
        except KalshiError as e:                           # e.g. invalid_market_combination, conflicting_leg_outcomes
            return RfqResult("error", market_ticker=res.market_ticker, max_fair_price=fair, detail=f"{e.code}: {e.message}")
        deadline, best = self._clock() + self.wait_s, None
        while True:
            for q in await self.quotes(res.rfq_id):
                cost, side, conv = quote_cost(q, self.convention)
                res.quotes_seen += 1
                if cost is not None and (best is None or cost < best[0]):
                    best = (cost, side, conv, q)
            if best is not None and best[0] <= fair:
                break                                      # good enough: take it now, quotes on combos do not wait
            if self._clock() >= deadline:
                break
            await self._sleep(self.poll_s)
        if best is None:
            res.status, res.detail = "no_quotes", "no maker quoted both sides before the wait ended; the RFQ is left to expire"
            await self._cleanup(res.rfq_id)
            return res
        cost, side, conv, q = best
        res.price, res.quote_id, res.accepted_side = cost, str(q.get("quote_id") or q.get("id") or ""), side
        if cost > fair:
            res.status = "rejected_price"
            res.detail = f"best quote ${cost} is above the walk-away price ${fair}: not accepted, the RFQ is left to expire"
            await self._cleanup(res.rfq_id)
            return res
        try:
            await self.accept(res.rfq_id, res.quote_id, side)
        except KalshiError as e:
            res.status, res.detail = "error", f"accept failed: {e.code}: {e.message}"
            return res
        res.status, res.detail = "accepted", f"accepted at ${cost} (walk-away ${fair}), reading '{conv}', side sent '{side}'"
        if verify:
            await self._sleep(4.5)                         # 3 s for the maker to confirm + 1 s execution timer
            held = await self.position_side(res.market_ticker)
            if held == "no":
                self.halted = f"the fill on {res.market_ticker} is on the NO side: the quote convention is the other one. Combos halted."
                res.status, res.detail = "wrong_side", self.halted
            elif held == "":
                res.detail += "; no position yet (the maker may not have confirmed)"
        return res

    async def _cleanup(self, rfq_id: str) -> None:
        if self.on_reject == "delete":
            await self.delete_rfq(rfq_id)
