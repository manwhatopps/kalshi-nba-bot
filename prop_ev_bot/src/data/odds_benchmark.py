"""Optional sharp-book benchmark (The Odds API). Nothing in the pipeline needs it: without ODDS_API_KEY every call
returns an empty frame. When present, a de-vigged book probability is shown beside our model and Kalshi's price, as a
second opinion on the same line. It never replaces the fee-adjusted Kalshi calculation.
"""
from __future__ import annotations

import math

import pandas as pd
from scipy.stats import norm

from .common import norm_name

BASE = "https://api.the-odds-api.com/v4"
SPORT_KEY = {"nba": "basketball_nba", "nfl": "americanfootball_nfl"}
MARKETS = {
    "nba": {"player_points": "pts", "player_rebounds": "reb", "player_assists": "ast", "player_threes": "fg3m",
            "player_points_rebounds_assists": "pra"},
    "nfl": {"player_pass_yds": "pass_yds", "player_rush_yds": "rush_yds", "player_reception_yds": "rec_yds",
            "player_receptions": "rec", "player_anytime_td": "td"},
}


def american_to_prob(odds: float) -> float:
    """-110 -> 0.5238, +150 -> 0.4 (the price's implied probability, vig included)."""
    odds = float(odds)
    return 100.0 / (odds + 100.0) if odds > 0 else -odds / (-odds + 100.0)


def decimal_to_prob(odds: float) -> float:
    return 1.0 / float(odds)


def devig(p_over: float, p_under: float, method: str = "multiplicative") -> tuple[float, float]:
    """Remove the bookmaker's margin from a two-way price.
    multiplicative: scale both so they sum to 1. power: find k with p_over**k + p_under**k = 1 (takes more of the
    margin off the longshot side, which is where books put it)."""
    if not (0 < p_over < 1 and 0 < p_under < 1):
        raise ValueError("implied probabilities must be between 0 and 1")
    if method == "multiplicative":
        s = p_over + p_under
        return p_over / s, p_under / s
    if method == "power":
        lo, hi = 0.5, 5.0
        for _ in range(80):
            k = (lo + hi) / 2
            lo, hi = (k, hi) if p_over ** k + p_under ** k > 1 else (lo, k)
        return p_over ** k, p_under ** k
    raise ValueError(method)


def move_line(p_over_at: float, book_line: float, target_line: float, sd: float) -> float:
    """Re-price a book's over probability at `book_line` to a different line, assuming a normal spread `sd`.
    Kalshi's "N+" is the over at N - 0.5."""
    if sd <= 0:
        raise ValueError("sd must be positive")
    mean = book_line + sd * norm.ppf(min(max(p_over_at, 1e-6), 1 - 1e-6))
    return float(1 - norm.cdf((target_line - mean) / sd))


def fetch_props(sport: str, api_key: str | None, bookmakers: str = "pinnacle,draftkings,fanduel", timeout: float = 20) -> pd.DataFrame:
    """De-vigged over probabilities per player, stat and line. Empty when there is no key or the call fails."""
    cols = ["name_key", "stat", "book_line", "p_over", "book", "event"]
    if not api_key:
        return pd.DataFrame(columns=cols)
    import httpx
    rows = []
    try:
        ev = httpx.get(f"{BASE}/sports/{SPORT_KEY[sport]}/events", params={"apiKey": api_key}, timeout=timeout).json()
        for e in ev:
            j = httpx.get(f"{BASE}/sports/{SPORT_KEY[sport]}/events/{e['id']}/odds", timeout=timeout,
                          params={"apiKey": api_key, "regions": "us,eu", "markets": ",".join(MARKETS[sport]), "oddsFormat": "american",
                                  "bookmakers": bookmakers}).json()
            for b in j.get("bookmakers", []):
                for mk in b.get("markets", []):
                    stat, sides = MARKETS[sport].get(mk.get("key")), {}
                    for o in mk.get("outcomes", []):
                        sides.setdefault((o.get("description"), o.get("point")), {})[str(o.get("name")).lower()] = o.get("price")
                    for (who, point), s in sides.items():
                        if stat and "over" in s and "under" in s:
                            p, _ = devig(american_to_prob(s["over"]), american_to_prob(s["under"]))
                            rows.append(dict(name_key=norm_name(who), stat=stat, book_line=float(point), p_over=p, book=b.get("key"),
                                             event=f"{e.get('away_team')} @ {e.get('home_team')}"))
    except Exception:
        pass
    return pd.DataFrame(rows, columns=cols)


def kalshi_line_prob(book: pd.DataFrame, name_key: str, stat: str, line: float, sd: float) -> float | None:
    """The book's de-vigged probability that the player reaches Kalshi's `line` or more, or None if the book has no price."""
    b = book[(book.name_key == name_key) & (book.stat == stat)]
    if b.empty or not math.isfinite(sd) or sd <= 0:
        return None
    b = b.assign(d=(b.book_line - (line - 0.5)).abs()).sort_values("d")
    r = b.iloc[0]
    return move_line(float(r.p_over), float(r.book_line), line - 0.5, sd)
