"""Shared pieces for the data loaders: a download-once cache, name keys, team codes and the stat catalogue."""
from __future__ import annotations

import re
import time
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"

# stat key -> (label, kind). "count" stats are small integers priced with a count distribution;
# "quantile" stats are priced from quantile regressions.
NBA_STATS = {"pts": "quantile", "reb": "count", "ast": "count", "fg3m": "count", "pra": "quantile"}
NFL_STATS = {"pass_yds": "quantile", "rush_yds": "quantile", "rec_yds": "quantile", "rec": "count", "td": "count"}
STATS = {"nba": NBA_STATS, "nfl": NFL_STATS}

# Kalshi series stat code (after KXNBA / KXNFL, without the PROT suffix) -> our stat key
SERIES_STAT = {
    "nba": {"PTS": "pts", "REB": "reb", "AST": "ast", "3PT": "fg3m", "PRA": "pra"},
    "nfl": {"PASSYDS": "pass_yds", "RSHYDS": "rush_yds", "RECYDS": "rec_yds", "REC": "rec", "ANYTD": "td", "TD": "td"},
}

# data-source team code -> the code Kalshi uses in tickers
TEAM_ALIAS = {
    "nba": {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX", "BRK": "BKN", "CHO": "CHA"},
    "nfl": {"LA": "LAR", "JAC": "JAX", "WSH": "WAS", "OAK": "LV", "SD": "LAC", "STL": "LAR"},
}
NBA_TEAMS = "ATL BKN BOS CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN NOP NYK OKC ORL PHI PHX POR SAC SAS TOR UTA WAS".split()
NFL_TEAMS = "ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LAC LAR LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS".split()
TEAMS = {"nba": NBA_TEAMS, "nfl": NFL_TEAMS}
MONTHS = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def norm_name(name) -> str:
    """'Nikola Jokić' / 'Jaren Jackson Jr.' -> 'nikola jokic' / 'jaren jackson'. Used only to join sources."""
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    parts = [p for p in re.sub(r"[^a-z ]", " ", s.replace("'", "").replace(".", "")).split() if p not in SUFFIXES]
    return " ".join(parts)


def team_code(sport: str, code) -> str:
    code = str(code).upper()
    return TEAM_ALIAS[sport].get(code, code)


def split_game_code(sport: str, game: str) -> tuple[pd.Timestamp, str, str] | None:
    """'26DEC01ATLMIA' -> (2026-12-01, 'ATL', 'MIA'): date, away team, home team."""
    m = re.match(r"^(\d{2})([A-Z]{3})(\d{2})([A-Z]+)$", game or "")
    if not m or m.group(2) not in MONTHS:
        return None
    day = pd.Timestamp(year=2000 + int(m.group(1)), month=MONTHS[m.group(2)], day=int(m.group(3)))
    rest, known = m.group(4), set(TEAMS[sport]) | set(TEAM_ALIAS[sport])
    for i in (3, 2):
        a, h = rest[:i], rest[i:]
        if a in known and h in known:
            return day, team_code(sport, a), team_code(sport, h)
    return None


def cached(url: str, name: str, max_age_h: float = 1e9, timeout: float = 600) -> Path:
    """Download `url` to data/cache/`name` unless a fresh enough copy is already there. Raw files are never committed."""
    import httpx
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / name
    if f.exists() and (time.time() - f.stat().st_mtime) / 3600 <= max_age_h:
        return f
    try:
        r = httpx.get(url, timeout=timeout, follow_redirects=True)
        r.raise_for_status()
        f.write_bytes(r.content)
    except Exception:
        if not f.exists():                                   # an older copy is better than none
            raise
    return f
