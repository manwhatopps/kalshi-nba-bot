"""Real pre-game Kalshi prop prices for settled markets: what a taker actually paid for each side before the game,
and how the market resolved. This is the price series the backtest trades against.

The files are summaries of Kalshi's public trade tape built by the parent project (`data/prop_pre*.parquet`,
`data/results*.parquet`; optionally `data/prop_pre_fills.parquet`, which adds a decision-time price and a closing price).
Point KALSHI_HISTORY_DIR somewhere else to use your own. When no history is found the backtest says so and falls back to
a simulated market, which is a plumbing check and no evidence about edge.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, SERIES_STAT, norm_name, split_game_code

PAIRS = (("prop_pre_prior.parquet", "results_prior.parquet"), ("prop_pre.parquet", "results.parquet"))
DECIDE_MIN, CLOSE_MIN = 60.0, 20.0        # decide an hour before the start; "close" = trades in the final 20 minutes


def history_dir() -> Path:
    return Path(os.getenv("KALSHI_HISTORY_DIR") or ROOT.parent / "data")


def series_stat(sport: str, series: str) -> tuple[str | None, bool]:
    """'KXNBAREBPROT' -> ('reb', True). Protected and standard markets are different contracts and are never merged."""
    prefix = "KXNBA" if sport == "nba" else "KXNFL"
    if not series.startswith(prefix):
        return None, False
    code = series[len(prefix):]
    prot = code.endswith("PROT")
    return SERIES_STAT[sport].get(code[:-4] if prot else code), prot


def _fills(d: Path) -> pd.DataFrame | None:
    f = d / "prop_pre_fills.parquet"
    if not f.exists():
        return None
    t = pd.read_parquet(f, columns=["ticker", "mins", "yes_price", "taker_side", "count"])
    early = t[t.mins <= -DECIDE_MIN].sort_values("mins")
    last = early.groupby(["ticker", "taker_side"]).yes_price.last().unstack()
    out = pd.DataFrame({"entry_yes": last.get("yes"), "entry_no": 1 - last.get("no")})
    late = t[t.mins > -CLOSE_MIN]
    out["close"] = (late.yes_price * late["count"]).groupby(late.ticker).sum() / late["count"].groupby(late.ticker).sum()
    return out.reset_index()


def load(sport: str, directory: Path | None = None) -> pd.DataFrame:
    """One row per settled prop market: ticker, series, stat, protected, game_date, away, home, player, name_key, line
    (the market pays YES at `line` or more), yes_cost / no_cost (taker prices), close (if known) and y (1 = resolved YES)."""
    d = directory or history_dir()
    parts = []
    for pre_f, res_f in PAIRS:
        if not ((d / pre_f).exists() and (d / res_f).exists()):
            continue
        p = pd.read_parquet(d / pre_f)
        p = p[p.league == sport.upper()]
        w = p.pivot_table(index=["ticker", "series", "game", "result"], columns="taker_side", values="cost").reset_index()
        for c in ("yes", "no"):
            if c not in w:
                w[c] = np.nan
        r = pd.read_parquet(d / res_f, columns=["ticker", "title", "floor_strike", "tipoff"])
        parts.append(w.merge(r.drop_duplicates("ticker"), on="ticker", how="inner"))
    if not parts:
        return pd.DataFrame()
    m = pd.concat(parts, ignore_index=True).drop_duplicates("ticker")
    st = m.series.map(lambda s: series_stat(sport, s))
    m["stat"], m["protected"] = st.str[0], st.str[1]
    m = m[m.stat.notna() & m.result.isin(["yes", "no"])].copy()
    g = m.game.map(lambda c: split_game_code(sport, c))
    m = m[g.notna()].copy()
    g = g[g.notna()]
    m["game_date"], m["away"], m["home"] = g.str[0].values, g.str[1].values, g.str[2].values
    m["player"] = m.title.str.replace(r"(:| records ).*$", "", regex=True).str.strip()
    m["name_key"] = m.player.map(norm_name)
    m["line"] = np.ceil(m.floor_strike.fillna(0.5))
    m["y"] = (m.result == "yes").astype(int)
    m = m.rename(columns={"yes": "yes_cost", "no": "no_cost"})
    m["close"] = np.nan
    fl = _fills(d)
    if fl is not None:                       # a price from an hour before the start, so the closing price is a later, separate fact
        m = m.drop(columns=["close"]).merge(fl, on="ticker", how="left")
        m["yes_cost"], m["no_cost"] = m.entry_yes, m.entry_no
        m = m.drop(columns=["entry_yes", "entry_no"])
    m = m[m.yes_cost.notna() | m.no_cost.notna()]
    cols = ["ticker", "series", "stat", "protected", "game", "game_date", "away", "home", "player", "name_key", "line",
            "yes_cost", "no_cost", "close", "y", "tipoff"]
    return m[cols].sort_values(["game_date", "ticker"]).reset_index(drop=True)


def lines_from_quotes(q: pd.DataFrame) -> pd.DataFrame:
    """Kalshi's own spread and total for each game, read off its ladders of strikes.

    q: one row per ladder rung with columns game, away, home, kind ('spread' | 'total'), team (spread rungs: the team
    that must win by more than `strike`), strike, price (probability of YES). The line is the strike where the price
    crosses 50%. Returns game, home_spread (points the home team is favoured by) and total."""
    rows = []
    for (game, away, home), g in q.groupby(["game", "away", "home"]):
        rec = dict(game=game, home_spread=np.nan, total=np.nan)
        t = g[g.kind == "total"].sort_values("strike")
        if len(t) >= 2:
            rec["total"] = float(np.interp(0.5, t.price.values[::-1], t.strike.values[::-1]))
        s = g[g.kind == "spread"]
        if len(s) >= 2:
            x = np.where(s.team == home, s.strike, -s.strike)            # home margin threshold
            p = np.where(s.team == home, s.price, 1 - s.price)           # P(home margin > x)
            o = np.argsort(x)
            rec["home_spread"] = float(np.interp(0.5, p[o][::-1], x[o][::-1]))
        rows.append(rec)
    return pd.DataFrame(rows, columns=["game", "home_spread", "total"])


def game_lines(sport: str, directory: Path | None = None) -> pd.DataFrame:
    """Historical Kalshi spread / total per game (from `game_pre.parquet`): game_date, away, home, home_spread, total."""
    f = (directory or history_dir()) / "game_pre.parquet"
    cols = ["game", "game_date", "away", "home", "home_spread", "total"]
    if not f.exists():
        return pd.DataFrame(columns=cols)
    d = pd.read_parquet(f)
    d = d[(d.league == sport.upper()) & d.kind.isin(["spread", "total"]) & d.floor_strike.notna() & d.pre.between(0.03, 0.97)].copy()
    g = d.game.map(lambda c: split_game_code(sport, c))
    d = d[g.notna()].copy()
    g = g[g.notna()]
    d["game_date"], d["away"], d["home"] = g.str[0].values, g.str[1].values, g.str[2].values
    code = d.ticker.str.split("-").str[-1].str.replace(r"[\d.]+$", "", regex=True)
    from .common import team_code
    d["team"] = code.map(lambda c: team_code(sport, c))
    q = d.rename(columns={"floor_strike": "strike", "pre": "price"})[["game", "away", "home", "kind", "team", "strike", "price"]]
    out = lines_from_quotes(q).merge(d[["game", "game_date", "away", "home"]].drop_duplicates("game"), on="game")
    return out[cols]


def attach_lines(logs: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """Add `spread` (points this row's team is favoured by) and `total` to player logs from per-game lines."""
    if lines.empty:
        return logs.assign(spread=np.nan, total=np.nan) if "spread" not in logs else logs
    L = lines.assign(game_date=pd.to_datetime(lines.game_date).astype("datetime64[ns]"))
    h = L.rename(columns={"home": "team", "home_spread": "spread"})[["game_date", "team", "spread", "total"]]
    a = L.assign(spread=-L.home_spread).rename(columns={"away": "team"})[["game_date", "team", "spread", "total"]]
    both = pd.concat([h, a], ignore_index=True).drop_duplicates(["game_date", "team"])
    d = logs.drop(columns=[c for c in ("spread", "total") if c in logs]).copy()
    d["_d"] = pd.to_datetime(d.game_date).astype("datetime64[ns]")
    d = d.merge(both.rename(columns={"game_date": "_d"}), on=["_d", "team"], how="left")
    return d.drop(columns=["_d"])
