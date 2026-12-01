"""Top-down pricing: the fair probability of a Kalshi prop taken from sportsbooks instead of from a model.

Sportsbooks see injury news, lineups and sharp money within seconds; a box-score model does not (it lost to Kalshi's own
price in the backtest for exactly that reason). This module turns several books' two-way prices on the SAME line into
one no-vig probability:

 1. each book's Over/Under pair is stripped of its margin (power method by default; multiplicative and Shin available);
 2. a book line is used for a Kalshi contract only when it is the exact same question: Over 6.5 is Kalshi's "7+" YES and
    Under 6.5 is its NO. Over 6.5 is never used for 6+ or 8+, and whole-number lines (which can push) are never used;
 3. at least `min_books` different books must quote both sides of that exact line;
 4. the consensus is a weighted mean (sharper, higher-limit books count more) and the spread between books is tracked:
    when they disagree by more than `max_std`, one of them is stale or wrong and the prop is rejected.

Data comes from The Odds API (v4). The same parser reads live responses, saved responses (fixtures) and the labelled
mock used when there is no key, so every path exercises the same code.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from ..data.common import norm_name

BASE = "https://api.the-odds-api.com/v4"
ET = ZoneInfo("America/New_York")
SPORT_KEY = {"nba": "basketball_nba", "nfl": "americanfootball_nfl"}
MARKETS = {
    "nba": {"player_points": "pts", "player_rebounds": "reb", "player_assists": "ast", "player_threes": "fg3m",
            "player_points_rebounds_assists": "pra"},
    "nfl": {"player_pass_yds": "pass_yds", "player_rush_yds": "rush_yds", "player_reception_yds": "rec_yds",
            "player_receptions": "rec", "player_anytime_td": "td"},
}
# Sharper, higher-limit books move first and are harder to beat, so they count for more. Unknown books count 1.
BOOK_WEIGHTS = {"pinnacle": 3.0, "circasports": 3.0, "betonlineag": 2.0, "draftkings": 1.5, "fanduel": 1.5, "lowvig": 1.5,
                "betmgm": 1.0, "williamhill_us": 1.0, "espnbet": 1.0, "betrivers": 0.75, "fanatics": 0.75, "hardrockbet": 0.75,
                "bovada": 0.75, "ballybet": 0.5, "betus": 0.5, "mybookieag": 0.5}
EXCLUDED_BOOKS = {"kalshi", "polymarket"}            # the venue being priced can never be evidence about itself
METHODS = ("power", "multiplicative", "shin")
# A two-way pair should add to a little over 1. Outside this band it is a broken or half-updated quote.
MIN_BOOKSUM, MAX_BOOKSUM = 1.0, 1.20

TEAM_NAMES = {
    "nba": {"Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN", "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI",
            "Cleveland Cavaliers": "CLE", "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
            "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND", "Los Angeles Clippers": "LAC",
            "LA Clippers": "LAC", "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM", "Miami Heat": "MIA", "Milwaukee Bucks": "MIL",
            "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NOP", "New York Knicks": "NYK", "Oklahoma City Thunder": "OKC",
            "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI", "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR",
            "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS", "Toronto Raptors": "TOR", "Utah Jazz": "UTA", "Washington Wizards": "WAS"},
    "nfl": {"Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF", "Carolina Panthers": "CAR",
            "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL", "Denver Broncos": "DEN",
            "Detroit Lions": "DET", "Green Bay Packers": "GB", "Houston Texans": "HOU", "Indianapolis Colts": "IND",
            "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC",
            "Los Angeles Rams": "LAR", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN", "New England Patriots": "NE",
            "New Orleans Saints": "NO", "New York Giants": "NYG", "New York Jets": "NYJ", "Philadelphia Eagles": "PHI",
            "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
            "Tennessee Titans": "TEN", "Washington Commanders": "WAS"},
}
# nickname or short form (after basic normalising) -> the name the other source uses
ALIASES = {
    "nic claxton": "nicolas claxton", "cam thomas": "cameron thomas", "cam johnson": "cameron johnson", "herb jones": "herbert jones",
    "bub carrington": "carlton carrington", "moe wagner": "moritz wagner", "mo bamba": "mohamed bamba", "alex sarr": "alexandre sarr",
    "nah shon hyland": "bones hyland", "nahshon hyland": "bones hyland", "ron holland": "ronald holland", "tristan da silva": "tristan dasilva",
    "kj martin": "kenyon martin", "vince williams": "vincent williams", 
    "hollywood brown": "marquise brown", "gabe davis": "gabriel davis", "josh palmer": "joshua palmer", "ken walker": "kenneth walker",
    "chig okonkwo": "chigoziem okonkwo", "mitch trubisky": "mitchell trubisky", "tank dell": "nathaniel dell", "bam knight": "zonovan knight",
    "pat mahomes": "patrick mahomes", "cam ward": "cameron ward", "cam skattebo": "cameron skattebo", 
"amonra st brown": "amon ra st brown",
}


# ------------------------------------------------------------------------------------------------ names and lines
def player_key(name) -> str:
    """One key per player across sources: lower case, no accents, punctuation or Jr./Sr./III, then known nicknames."""
    k = norm_name(name)
    return ALIASES.get(k, k)


def kalshi_threshold(point) -> int | None:
    """The Kalshi "N+" contract a book line is the same question as, or None when there is none.
    Over 6.5 <=> 7+ YES. A whole-number line (Over 7) can push, so it is not the same question as any Kalshi contract."""
    try:
        x = float(point)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or x < 0 or abs((x * 2) % 2 - 1) > 1e-9:       # must be exactly a half
        return None
    return int(round(x + 0.5))


def book_point(threshold) -> float:
    """The only book line that matches a Kalshi "N+" contract: N - 0.5."""
    return float(threshold) - 0.5


def american_to_prob(odds) -> float:
    o = float(odds)
    if o == 0:
        raise ValueError("american odds cannot be 0")
    return 100.0 / (o + 100.0) if o > 0 else -o / (-o + 100.0)


# ------------------------------------------------------------------------------------------------ devig
def devig(p_over: float, p_under: float, method: str = "power") -> tuple[float, float]:
    """No-vig probabilities from a two-way pair of implied probabilities.

    multiplicative: divide both by their sum (margin spread in proportion).
    power:          the k with p_over^k + p_under^k = 1 (more of the margin comes off the longshot).
    shin:           Shin's model of a book protecting itself against informed bettors; closed form for two outcomes."""
    if not (0 < p_over < 1 and 0 < p_under < 1):
        raise ValueError("implied probabilities must be between 0 and 1")
    s = p_over + p_under
    if method == "multiplicative":
        return p_over / s, p_under / s
    if method == "power":
        if abs(s - 1) < 1e-12:
            return p_over, p_under
        lo, hi = 1e-3, 50.0
        for _ in range(200):
            k = (lo + hi) / 2
            lo, hi = (k, hi) if p_over ** k + p_under ** k > 1 else (lo, k)
        a, b = p_over ** k, p_under ** k
        return a / (a + b), b / (a + b)
    if method == "shin":
        if s <= 1 + 1e-12:
            return p_over / s, p_under / s
        d = p_over - p_under
        z = ((s - 1) * (d * d - s)) / (s * (d * d - 1))
        f = lambda p: (math.sqrt(z * z + 4 * (1 - z) * p * p / s) - z) / (2 * (1 - z))
        a, b = f(p_over), f(p_under)
        return a / (a + b), b / (a + b)
    raise ValueError(f"devig method must be one of {METHODS}")


# ------------------------------------------------------------------------------------------------ quotes
@dataclass(frozen=True)
class Quote:
    """One book's two-way price on one player line."""
    book: str
    sport: str
    date: dt.date                 # US Eastern date of the game
    away: str                     # Kalshi team codes
    home: str
    player: str
    key: str                      # player_key(player)
    stat: str
    point: float
    over: float                   # American odds
    under: float
    commence: float               # game start, epoch seconds
    event_id: str = ""


def parse_event(sport: str, ev: dict) -> list[Quote]:
    """Quotes from one Odds API event-odds response. Only pairs with both sides priced are kept: a one-sided price
    cannot be stripped of its margin."""
    teams = TEAM_NAMES[sport]
    away, home = teams.get(ev.get("away_team", "")), teams.get(ev.get("home_team", ""))
    try:
        start = dt.datetime.fromisoformat(str(ev.get("commence_time", "")).replace("Z", "+00:00"))
    except ValueError:
        return []
    if away is None or home is None:
        return []
    out = []
    for b in ev.get("bookmakers") or []:
        book = str(b.get("key", "")).lower()
        if not book or book in EXCLUDED_BOOKS:
            continue
        for mk in b.get("markets") or []:
            stat = MARKETS[sport].get(str(mk.get("key", "")).replace("_alternate", ""))
            if stat is None:
                continue
            sides = defaultdict(dict)
            for o in mk.get("outcomes") or []:
                name, who = str(o.get("name", "")).strip().lower(), o.get("description")
                point = o.get("point")
                if stat == "td" and point is None:
                    point = 0.5                                  # "anytime touchdown" is the 1+ contract
                side = {"over": "over", "yes": "over", "under": "under", "no": "under"}.get(name)
                if side and who and point is not None and o.get("price") is not None:
                    sides[(who, float(point))][side] = float(o["price"])
            for (who, point), s in sides.items():
                if "over" in s and "under" in s:
                    out.append(Quote(book, sport, start.astimezone(ET).date(), away, home, who, player_key(who), stat, point,
                                     s["over"], s["under"], start.timestamp(), str(ev.get("id", ""))))
    return out


def load_fixture(path, sport: str) -> list[Quote]:
    """Saved Odds API event-odds responses (a JSON list, or {"events": [...]}): tests and offline runs."""
    d = json.loads(Path(path).read_text())
    events = d.get(sport) or d.get("events") or [] if isinstance(d, dict) else d
    return [q for ev in events for q in parse_event(sport, ev)]


async def fetch_quotes(sport: str, api_key: str, *, regions: str = "us,us2,eu", bookmakers: str = "", markets: list[str] | None = None,
                       transport=None, timeout: float = 20.0, max_events: int | None = None, until: float | None = None) -> tuple[list[Quote], dict]:
    """Live quotes from The Odds API. Returns (quotes, meta). The key travels as a URL parameter, so no URL and no
    exception text from the HTTP layer is ever logged or returned: failures are reported as a status code only."""
    import httpx
    meta = dict(source="the-odds-api", events=0, errors=[], credits_remaining=None, credits_used=None)
    params = {"apiKey": api_key}
    quotes: list[Quote] = []
    async with httpx.AsyncClient(timeout=timeout, transport=transport) as h:
        try:
            r = await h.get(f"{BASE}/sports/{SPORT_KEY[sport]}/events", params=params)
        except httpx.HTTPError as e:
            meta["errors"].append(f"events: {type(e).__name__}")
            return quotes, meta
        if r.status_code != 200:
            meta["errors"].append(f"events: HTTP {r.status_code}")
            return quotes, meta
        now = dt.datetime.now(dt.timezone.utc).timestamp()
        events = []
        for e in r.json():
            try:
                t = dt.datetime.fromisoformat(str(e.get("commence_time", "")).replace("Z", "+00:00")).timestamp()
            except ValueError:
                continue
            if t > now and (until is None or t <= until):        # pre-game only
                events.append(e)
        q = {**params, "regions": regions, "markets": ",".join(markets or MARKETS[sport]), "oddsFormat": "american"}
        if bookmakers:
            q["bookmakers"] = bookmakers
        for e in events[:max_events]:
            try:
                r = await h.get(f"{BASE}/sports/{SPORT_KEY[sport]}/events/{e['id']}/odds", params=q)
            except httpx.HTTPError as ex:
                meta["errors"].append(f"odds: {type(ex).__name__}")
                continue
            meta["credits_remaining"] = r.headers.get("x-requests-remaining", meta["credits_remaining"])
            meta["credits_used"] = r.headers.get("x-requests-used", meta["credits_used"])
            if r.status_code != 200:
                meta["errors"].append(f"odds: HTTP {r.status_code}")
                if r.status_code in (401, 429):                  # bad key or out of credits: stop spending calls
                    break
                continue
            meta["events"] += 1
            quotes += parse_event(sport, r.json())
    return quotes, meta


# ------------------------------------------------------------------------------------------------ consensus
@dataclass
class Fair:
    """The books' no-vig view of one exact Kalshi contract."""
    sport: str
    date: dt.date
    away: str
    home: str
    key: str
    player: str
    stat: str
    threshold: int
    p_yes: float = float("nan")
    n_books: int = 0
    std: float = 0.0
    books: dict = field(default_factory=dict)       # book -> its no-vig P(yes)
    commence: float = 0.0
    ok: bool = False
    reason: str = ""

    @property
    def se(self) -> float:
        """Standard error of the consensus: how far the average of this many books could itself be off."""
        return self.std / math.sqrt(self.n_books) if self.n_books else 0.0

    @property
    def id(self) -> tuple:
        return (self.sport, self.date, self.away, self.home, self.key, self.stat, self.threshold)


def consensus(quotes: list[Quote], *, method: str = "power", weights: dict | None = None, min_books: int = 3,
              max_std: float = 0.03) -> dict[tuple, Fair]:
    """Group quotes by the exact Kalshi contract they answer and build one fair probability per contract."""
    if method not in METHODS:
        raise ValueError(f"devig method must be one of {METHODS}")
    w = {**BOOK_WEIGHTS, **(weights or {})}
    groups: dict[tuple, dict] = defaultdict(dict)
    info = {}
    for q in quotes:
        n = kalshi_threshold(q.point)
        if n is None or q.book in EXCLUDED_BOOKS:
            continue
        try:
            po, pu = american_to_prob(q.over), american_to_prob(q.under)
        except ValueError:
            continue
        if not (0 < po < 1 and 0 < pu < 1) or not (MIN_BOOKSUM - 1e-9 <= po + pu <= MAX_BOOKSUM):
            continue                                                     # a broken or half-updated pair
        k = (q.sport, q.date, q.away, q.home, q.key, q.stat, n)
        groups[k][q.book] = devig(po, pu, method)[0]                     # one vote per book
        info[k] = q
    out = {}
    for k, books in groups.items():
        q = info[k]
        f = Fair(q.sport, q.date, q.away, q.home, q.key, q.player, q.stat, k[-1], n_books=len(books), books=dict(books), commence=q.commence)
        p = np.array(list(books.values()))
        wt = np.array([w.get(b, 1.0) for b in books])
        f.p_yes, f.std = float((p * wt).sum() / wt.sum()), float(p.std())
        if len(books) < min_books:
            f.reason = f"only {len(books)} book{'s' if len(books) != 1 else ''} quote both sides of this exact line (need {min_books})"
        elif f.std > max_std:
            f.reason = f"books disagree: spread of {f.std * 100:.1f} points across {len(books)} books (limit {max_std * 100:.1f})"
        else:
            f.ok = True
        out[k] = f
    return out


@dataclass
class SharpBook:
    """Fair values for a slate, looked up by the Kalshi contract."""
    fair: dict = field(default_factory=dict)
    source: str = "none"                 # the-odds-api | fixture | mock | provided
    meta: dict = field(default_factory=dict)

    @property
    def real(self) -> bool:
        return self.source in ("the-odds-api", "fixture", "provided")

    def lookup(self, sport: str, date, away: str, home: str, player: str, stat: str, threshold: int) -> tuple[Fair | None, str]:
        """(fair value, reason it is missing). Game date and both teams must agree, and the line must be exact."""
        key = player_key(player)
        f = self.fair.get((sport, date, away, home, key, stat, int(threshold)))
        if f is not None:
            return f, f.reason
        near = sorted(k[-1] for k in self.fair if k[:6] == (sport, date, away, home, key, stat))
        if near:
            return None, (f"no book line at exactly {book_point(threshold)} (books are at "
                          + ", ".join(str(book_point(n)) for n in near) + "): not the same question, skipped")
        if any(k[1:4] == (date, away, home) for k in self.fair):
            return None, "no sportsbook lists this player and stat"
        return None, "no sportsbook prices for this game"


def mock_events(sport: str, contracts: list[dict], seed: int = 0, books=("pinnacle", "draftkings", "fanduel", "betmgm", "betonlineag")) -> list[dict]:
    """Stand-in sportsbook data in The Odds API's own format, for running the pipeline with no key. Each book quotes the
    Kalshi midpoint plus a little noise and its usual margin, so the output says NOTHING about real value.
    contracts: dicts with away_name, home_name, commence (ISO), player, stat, threshold, mid."""
    rng = np.random.default_rng(seed)
    inv = {v: k for k, v in MARKETS[sport].items()}
    to_american = lambda p: round(-100 * p / (1 - p)) if p >= 0.5 else round(100 * (1 - p) / p)
    events: dict[tuple, dict] = {}
    for c in contracts:
        ev = events.setdefault((c["away_name"], c["home_name"], c["commence"]), dict(
            id=f"mock-{len(events)}", commence_time=c["commence"], away_team=c["away_name"], home_team=c["home_name"],
            bookmakers=[dict(key=b, markets={}) for b in books]))
        for i, b in enumerate(ev["bookmakers"]):
            p = float(np.clip(c["mid"] + rng.normal(0, 0.008), 0.05, 0.95))
            vig = 0.025 + 0.01 * i
            mk = b["markets"].setdefault(inv[c["stat"]], dict(key=inv[c["stat"]], outcomes=[]))
            pt = book_point(c["threshold"])
            mk["outcomes"] += [dict(name="Over", description=c["player"], price=to_american(min(p * (1 + vig), 0.985)), point=pt),
                               dict(name="Under", description=c["player"], price=to_american(min((1 - p) * (1 + vig), 0.985)), point=pt)]
    for ev in events.values():
        for b in ev["bookmakers"]:
            b["markets"] = list(b["markets"].values())
    return list(events.values())
