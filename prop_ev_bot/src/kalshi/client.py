"""Async Kalshi Trade API v2 client: REST with token-bucket rate limiting and retries, plus a small WebSocket helper.

What it handles so the rest of the bot does not have to:
  * two token buckets (read, write) sized to the account tier; public calls without a key get a much smaller bucket,
    because Kalshi limits unauthenticated traffic separately (measured: about 14 tokens a second, and a market
    listing costs 50)
  * the real cost of each endpoint is learned from the X-RateLimit-Cost response header
  * HTTP 429 has no Retry-After: back off exponentially with jitter, guided by X-RateLimit-Reset when present
  * fixed-point string fields (`*_dollars`, `*_fp`) are parsed to Decimal; legacy integer-cent fields are never used
  * writes are refused in paper mode, and refused on production unless the caller was explicitly allowed
  * prop series discovery, with protected and standard player markets kept apart
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import time
import uuid
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

import httpx

from .auth import Signer

DEFAULT_COST = 10
KNOWN_COSTS = {"/markets": 50, "/markets/trades": 50, "/series": 50, "/events": 50, "/events/multivariate": 50}     # until the header says otherwise
PUBLIC_RATE, PUBLIC_CAPACITY = 12.0, 300.0            # tokens a second without a key (measured about 14, capacity 600)
PUBLIC_START = 100.0                                  # a new process may follow another one: do not assume a full bucket
MAX_RETRIES = 12

# which Kalshi series is which prop. The protected twin of a series has the same code plus PROT.
NBA_STATS = {"PTS": "points", "REB": "rebounds", "AST": "assists", "PRA": "points+rebounds+assists", "3PT": "threes", "STL": "steals", "BLK": "blocks",
             "2D": "double-double", "3D": "triple-double"}
NFL_STATS = {"PASSYDS": "passing yards", "RSHYDS": "rushing yards", "RECYDS": "receiving yards", "REC": "receptions", "TD": "anytime touchdown",
             "ANYTD": "anytime touchdown", "PASSTDS": "passing touchdowns", "2TD": "2+ touchdowns", "FIRSTTD": "first touchdown"}
CORE = {"NBA": ("PTS", "REB", "AST", "PRA", "3PT"), "NFL": ("PASSYDS", "RSHYDS", "RECYDS", "REC", "TD", "ANYTD")}


class KalshiError(RuntimeError):
    def __init__(self, status: int, code: str, message: str, details=None):
        super().__init__(f"HTTP {status} {code}: {message}")
        self.status, self.code, self.message, self.details = status, code, message, details


class SafetyError(RuntimeError):
    """An order was about to be sent where the configuration does not allow one."""


def dec(x, default=None) -> Decimal | None:
    """A Kalshi fixed-point string as a Decimal ('0.5600' -> Decimal('0.5600')). None for missing or malformed."""
    if x is None or x == "":
        return default
    try:
        return Decimal(str(x))
    except (InvalidOperation, ValueError):
        return default


class TokenBucket:
    """Continuously refilling bucket. `acquire(cost)` waits until the bucket can pay."""

    def __init__(self, rate: float, capacity: float | None = None, clock=time.monotonic, sleep=asyncio.sleep, initial: float | None = None):
        self.rate, self.capacity = float(rate), float(capacity if capacity is not None else rate)
        self.tokens = self.capacity if initial is None else min(float(initial), self.capacity)
        self._clock, self._sleep, self._t = clock, sleep, clock()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = self._clock()
        self.tokens = min(self.capacity, self.tokens + (now - self._t) * self.rate)
        self._t = now

    async def acquire(self, cost: float) -> float:
        """Returns the seconds waited."""
        cost, waited = min(float(cost), self.capacity), 0.0
        async with self._lock:
            while True:
                self._refill()
                if self.tokens + 1e-9 >= cost:                      # tolerance: a refill that lands a hair short must not spin forever
                    self.tokens = max(self.tokens - cost, 0.0)
                    return waited
                need = max((cost - self.tokens) / self.rate, 1e-3)
                waited += need
                await self._sleep(need)

    def drain(self) -> None:
        """After a 429 the server says we are empty: believe it."""
        self._refill()
        self.tokens = 0.0


@dataclass(frozen=True)
class SeriesInfo:
    ticker: str
    title: str
    sport: str                 # NBA | NFL
    stat_code: str             # PTS, RECYDS, ...
    stat: str                  # plain name
    protected: bool            # Protected Player Market: separate ticker, price and injury settlement rule
    fee_type: str = "quadratic"
    fee_multiplier: Decimal = Decimal("1")

    @property
    def twin(self) -> str:
        """The ticker of the same prop in the other class (standard <-> protected)."""
        return self.ticker[:-4] if self.protected else self.ticker + "PROT"


def classify_series(ticker: str, title: str = "", fee_type: str = "quadratic", fee_multiplier="1") -> SeriesInfo | None:
    """Which player prop a series ticker is, or None if it is not one we know. Protected is decided by the PROT suffix
    and cross-checked against the title, so a renamed series cannot be silently treated as standard."""
    m = re.match(r"^KX(NBA|NFL)(.+)$", ticker)
    if not m:
        return None
    sport, rest = m.group(1), m.group(2)
    protected = rest.endswith("PROT")
    code = rest[:-4] if protected else rest
    table = NBA_STATS if sport == "NBA" else NFL_STATS
    if code not in table:
        return None
    if ("protected" in title.lower()) != protected and title:
        protected = True                     # the title says protected: trust the more cautious reading
    return SeriesInfo(ticker, title, sport, code, table[code], protected, fee_type or "quadratic", dec(fee_multiplier, Decimal("1")))


@dataclass(frozen=True)
class Market:
    ticker: str
    event_ticker: str
    series_ticker: str
    title: str
    status: str
    yes_bid: Decimal | None
    yes_ask: Decimal | None
    no_bid: Decimal | None
    no_ask: Decimal | None
    last_price: Decimal | None
    yes_bid_size: Decimal | None
    yes_ask_size: Decimal | None
    volume: Decimal | None
    open_interest: Decimal | None
    floor_strike: Decimal | None
    occurrence: str | None
    rules: str
    fetched_at: float
    raw: dict = field(repr=False, compare=False, default_factory=dict)

    @property
    def spread(self) -> Decimal | None:
        return None if self.yes_bid is None or self.yes_ask is None else self.yes_ask - self.yes_bid

    @property
    def protected(self) -> bool:
        return self.series_ticker.endswith("PROT")

    @property
    def player_code(self) -> str:
        p = self.ticker.split("-")
        return p[2] if len(p) >= 3 else ""

    @property
    def game_code(self) -> str:
        p = self.event_ticker.split("-")
        return p[1] if len(p) >= 2 else ""


def parse_market(m: dict, fetched_at: float | None = None) -> Market:
    """Only the fixed-point string fields are read. Integer-cent fields (yes_bid, yes_ask, ...) are legacy and ignored."""
    return Market(
        ticker=m["ticker"], event_ticker=m.get("event_ticker", ""), series_ticker=m["ticker"].split("-")[0], title=m.get("title", ""),
        status=m.get("status", ""), yes_bid=dec(m.get("yes_bid_dollars")), yes_ask=dec(m.get("yes_ask_dollars")), no_bid=dec(m.get("no_bid_dollars")),
        no_ask=dec(m.get("no_ask_dollars")), last_price=dec(m.get("last_price_dollars")), yes_bid_size=dec(m.get("yes_bid_size_fp")),
        yes_ask_size=dec(m.get("yes_ask_size_fp")), volume=dec(m.get("volume_fp")), open_interest=dec(m.get("open_interest_fp")),
        floor_strike=dec(m.get("floor_strike")), occurrence=m.get("occurrence_datetime") or m.get("expected_expiration_time"),
        rules=(m.get("rules_primary") or "")[:500], fetched_at=fetched_at if fetched_at is not None else time.time(), raw=m)


@dataclass(frozen=True)
class OrderBook:
    """Resting bids on each side, best first. To BUY yes you lift no-bids: a no bid at q is a yes offer at 1 - q."""
    ticker: str
    yes_bids: tuple[tuple[Decimal, Decimal], ...]
    no_bids: tuple[tuple[Decimal, Decimal], ...]
    fetched_at: float = 0.0

    def asks(self, side: str) -> list[tuple[Decimal, Decimal]]:
        """What can be bought on `side`, cheapest first: (price, contracts)."""
        other = self.no_bids if side == "yes" else self.yes_bids
        return [(Decimal("1") - p, q) for p, q in other]

    def bids(self, side: str) -> list[tuple[Decimal, Decimal]]:
        return list(self.yes_bids if side == "yes" else self.no_bids)

    def best_ask(self, side: str) -> Decimal | None:
        a = self.asks(side)
        return a[0][0] if a else None

    def best_bid(self, side: str) -> Decimal | None:
        b = self.bids(side)
        return b[0][0] if b else None


def parse_orderbook(ticker: str, ob: dict, fetched_at: float | None = None) -> OrderBook:
    fp = ob.get("orderbook_fp") or ob
    lv = lambda rows: tuple(sorted(((dec(p), dec(q)) for p, q in (rows or []) if dec(p) is not None and dec(q) is not None), reverse=True))
    return OrderBook(ticker, lv(fp.get("yes_dollars")), lv(fp.get("no_dollars")), fetched_at if fetched_at is not None else time.time())


class KalshiClient:
    def __init__(self, settings, signer: Signer | None = None, *, allow_live_orders: bool = False, transport: httpx.AsyncBaseTransport | None = None,
                 sleep=asyncio.sleep, clock=time.monotonic):
        self.s, self.signer, self.allow_live_orders, self._sleep = settings, signer, bool(allow_live_orders), sleep
        self._bases = list(settings.rest_urls)
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0), transport=transport, headers={"User-Agent": "kalshi-prop-ev-bot/0.1"})
        if signer is not None:      # Basic tier: the read bucket holds three seconds of budget, the write bucket one
            self.read = TokenBucket(settings.read_tokens_per_sec, settings.read_tokens_per_sec * 3, clock=clock, sleep=sleep)
            self.write = TokenBucket(settings.write_tokens_per_sec, clock=clock, sleep=sleep)
        else:
            self.read = TokenBucket(PUBLIC_RATE, PUBLIC_CAPACITY, clock=clock, sleep=sleep, initial=PUBLIC_START)
            self.write = TokenBucket(1.0, 10.0, clock=clock, sleep=sleep)
        self.costs: dict[str, float] = dict(KNOWN_COSTS)
        self.stats = dict(requests=0, retries=0, rate_limited=0, waited=0.0)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.aclose()

    # ------------------------------------------------------------------ core request
    @staticmethod
    def _template(path: str) -> str:
        """Group paths that differ only by an id, so a learned cost applies to the whole endpoint."""
        return re.sub(r"/(KX[^/]+|[0-9a-f]{8}-[0-9a-f-]{27,}|[A-Z0-9][A-Z0-9._-]{5,})(?=/|$)", "/{id}", path)

    async def request(self, method: str, path: str, *, params=None, json_body=None, auth: bool = False, write: bool = False):
        method = method.upper()
        if write:
            self._guard_write(method, path)
        if (auth or write) and self.signer is None:
            raise KalshiError(401, "no_api_key", f"{method} {path} needs KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH")
        key = self._template(path)
        bucket = self.write if write else self.read
        last: Exception | None = None
        for attempt in range(MAX_RETRIES + 1):
            self.stats["waited"] += await bucket.acquire(self.costs.get(key, DEFAULT_COST))
            base = self._bases[0]
            url = base + path
            headers = self.signer.headers(method, url) if self.signer is not None else {}
            try:
                self.stats["requests"] += 1
                r = await self._http.request(method, url, params=params, json=json_body, headers=headers)
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ProxyError) as e:
                last = e                                               # this host is unreachable from here: rotate to the other documented host
                if len(self._bases) > 1:
                    self._bases.append(self._bases.pop(0))
                await self._sleep(min(0.25 * 2 ** attempt, 8.0))
                continue
            except httpx.TransportError as e:
                last = e
                await self._sleep(min(0.5 * 2 ** attempt, 8.0))
                continue
            cost = r.headers.get("X-RateLimit-Cost")
            if cost:
                try:
                    self.costs[key] = float(cost)
                except ValueError:
                    pass
            if r.status_code == 429:
                self.stats["rate_limited"] += 1
                self.stats["retries"] += 1
                bucket.drain()
                await self._sleep(self._backoff(attempt, r.headers))
                continue
            if r.status_code in (500, 502, 503, 504) and attempt < MAX_RETRIES and not write:      # never blindly resend an order
                self.stats["retries"] += 1
                await self._sleep(min(0.5 * 2 ** attempt, 15.0) + random.uniform(0, 0.25))
                continue
            if r.status_code >= 400:
                try:
                    err = (r.json() or {}).get("error") or r.json()
                except Exception:
                    err = {}
                raise KalshiError(r.status_code, str(err.get("code", "http_error")), str(err.get("message", r.text[:300])), err.get("details"))
            return r.json() if r.content else {}
        raise KalshiError(429, "retries_exhausted", f"{method} {path} still failing after {MAX_RETRIES} retries ({last or 'rate limited'})")

    def _backoff(self, attempt: int, headers) -> float:
        """Kalshi sends no Retry-After. Exponential backoff with jitter; never shorter than what the bucket headers imply."""
        wait = min(0.5 * 2 ** attempt, 30.0)
        try:
            cost, remaining = float(headers.get("X-RateLimit-Cost", 0)), float(headers.get("X-RateLimit-Remaining", 0))
            if cost > remaining:
                rate = self.read.rate
                wait = max(wait, min((cost - remaining) / max(rate, 1e-6), 30.0))
        except (TypeError, ValueError):
            pass
        return wait + random.uniform(0, 0.25 * wait)

    def _guard_write(self, method: str, path: str) -> None:
        if self.s.paper_mode:
            raise SafetyError(f"PAPER_MODE is on: {method} {path} was not sent")
        if self.s.env == "prod" and not self.allow_live_orders:
            raise SafetyError(f"production orders are not enabled for this run: {method} {path} was not sent")

    async def paginate(self, path: str, key: str, params: dict | None = None, max_pages: int = 100) -> list[dict]:
        out, params = [], dict(params or {})
        for _ in range(max_pages):
            d = await self.request("GET", path, params=params)
            out += d.get(key) or []
            cur = d.get("cursor")
            if not cur:
                break
            params["cursor"] = cur
        return out

    # ------------------------------------------------------------------ public market data (no key needed)
    async def series(self, ticker: str) -> dict:
        return (await self.request("GET", f"/series/{ticker}")).get("series") or {}

    async def series_list(self, category: str = "Sports") -> list[dict]:
        return (await self.request("GET", "/series", params={"category": category})).get("series") or []

    async def prop_series(self, sport: str, core_only: bool = True, include_protected: bool = True) -> list[SeriesInfo]:
        """Every NBA or NFL player prop series Kalshi lists, standard and protected tagged apart, with its fee rule."""
        sport = sport.upper()
        out = []
        for s in await self.series_list("Sports"):
            info = classify_series(s.get("ticker", ""), s.get("title", ""), s.get("fee_type", "quadratic"), s.get("fee_multiplier", "1"))
            if info is None or info.sport != sport:
                continue
            if core_only and info.stat_code not in CORE[sport]:
                continue
            if info.protected and not include_protected:
                continue
            out.append(info)
        return sorted(out, key=lambda i: (i.stat_code, i.protected))

    async def markets(self, series_ticker: str | None = None, status: str = "open", tickers: list[str] | None = None, event_ticker: str | None = None) -> list[Market]:
        params = {"limit": 1000, "mve_filter": "exclude"}
        if status:
            params["status"] = status
        if series_ticker:
            params["series_ticker"] = series_ticker
        if event_ticker:
            params["event_ticker"] = event_ticker
        if tickers:
            params = {"tickers": ",".join(tickers), "limit": len(tickers)}
        now = time.time()
        return [parse_market(m, now) for m in await self.paginate("/markets", "markets", params)]

    async def orderbooks(self, tickers: list[str]) -> dict[str, OrderBook]:
        out, tickers = {}, list(dict.fromkeys(tickers))
        for i in range(0, len(tickers), 100):
            d = await self.request("GET", "/markets/orderbooks", params={"tickers": tickers[i:i + 100]})
            now = time.time()
            for ob in d.get("orderbooks") or []:
                out[ob["ticker"]] = parse_orderbook(ob["ticker"], ob, now)
        return out

    # ------------------------------------------------------------------ account (key needed)
    async def balance(self) -> Decimal:
        d = await self.request("GET", "/portfolio/balance", auth=True)
        return dec(d.get("balance_dollars"), Decimal("0")) if "balance_dollars" in d else (dec(d.get("balance"), Decimal("0")) / 100)

    async def resting_orders(self) -> list[dict]:
        return (await self.request("GET", "/portfolio/orders", params={"status": "resting"}, auth=True)).get("orders") or []

    async def positions(self) -> list[dict]:
        return (await self.request("GET", "/portfolio/positions", auth=True)).get("market_positions") or []

    # ------------------------------------------------------------------ orders
    @staticmethod
    def order_body(ticker: str, outcome: str, contracts, price, *, time_in_force: str = "good_till_canceled", post_only: bool = False,
                   client_order_id: str | None = None, expiration_ts: int | None = None) -> dict:
        """The V2 order body for BUYING `outcome` ('yes' or 'no') at `price` dollars. Kalshi's V2 book is single-sided
        in YES terms: buying YES at p is a bid at p; buying NO at p is an ask at 1 - p."""
        p, c = Decimal(str(price)), Decimal(str(contracts))
        if outcome not in ("yes", "no"):
            raise ValueError("outcome must be 'yes' or 'no'")
        if not (Decimal("0") < p < Decimal("1")) or c <= 0:
            raise ValueError("price must be between 0 and 1 dollars and contracts positive")
        if time_in_force not in ("good_till_canceled", "immediate_or_cancel", "fill_or_kill"):
            raise ValueError(f"bad time_in_force {time_in_force!r}")
        body = {"ticker": ticker, "side": "bid" if outcome == "yes" else "ask", "count": f"{c:.2f}", "price": f"{(p if outcome == 'yes' else 1 - p):.4f}",
                "time_in_force": time_in_force, "self_trade_prevention_type": "taker_at_cross", "post_only": bool(post_only),
                "client_order_id": client_order_id or str(uuid.uuid4())}
        if expiration_ts:
            body["expiration_time"] = int(expiration_ts)
        return body

    async def create_order(self, ticker: str, outcome: str, contracts, price, **kw) -> dict:
        return await self.request("POST", "/portfolio/events/orders", json_body=self.order_body(ticker, outcome, contracts, price, **kw), auth=True, write=True)

    async def cancel_order(self, order_id: str) -> dict:
        return await self.request("DELETE", f"/portfolio/events/orders/{order_id}", auth=True, write=True)

    # ------------------------------------------------------------------ websocket
    async def stream(self, channels: list[str], market_tickers: list[str] | None = None):
        """Yield messages from the WebSocket (needs a key). Used for the `communications` channel, where RFQ quotes arrive."""
        import websockets
        if self.signer is None:
            raise KalshiError(401, "no_api_key", "the WebSocket needs an API key")
        url = self.s.ws_url
        async with websockets.connect(url, additional_headers=self.signer.headers("GET", url)) as ws:
            params = {"channels": channels} | ({"market_tickers": market_tickers} if market_tickers else {})
            await ws.send(json.dumps({"id": 1, "cmd": "subscribe", "params": params}))
            async for raw in ws:
                yield json.loads(raw)
