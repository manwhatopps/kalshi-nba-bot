"""Leak-proof feature pipeline.

One rule, enforced structurally: a row's features are built only from games dated strictly before that row's game.
 * Player history: every rolling / expanding statistic is computed on values shifted by one game within the player.
 * Opponent and team context: built per team-game, shifted by one game within the team, then joined to the row.
   Two games on the same date cannot see each other because a team plays once a day.
 * Pre-game facts (home, rest days, the market's spread and total, who is listed out) are known before the start and
   are used as they are.
The target columns (the stat itself) are carried through untouched and are never read by `feature_columns()`.

`tests/test_no_leakage.py` proves the rule: it rewrites one game's stats to 999 and checks that every feature dated on
or before that game is bit-for-bit unchanged.

Upcoming games go through the same code: `add_upcoming()` appends rows whose stats are missing, so live features and
backtest features cannot drift apart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.common import STATS

WINDOWS = (5, 10)
EWM_HALFLIFE = 6
NBA_RATE = ("fga", "fta", "fg3a", "tov")
NFL_RATE = ("pass_att", "carries", "targets")
META = ["sport", "season", "game_id", "game_date", "team", "opponent", "home", "player_id", "player", "name_key", "position"]


def _g(s: pd.Series, keys, kind: str, w: int = 0, minp: int = 1, fn: str = "mean") -> pd.Series:
    """Grouped rolling / expanding / exponentially weighted statistic of `s`, returned on s's own index."""
    keys = keys if isinstance(keys, list) else [keys]
    gb = s.groupby(keys, sort=False)
    r = gb.rolling(w, min_periods=minp) if kind == "roll" else gb.expanding(min_periods=minp) if kind == "exp" else gb.ewm(halflife=w, min_periods=minp)
    out = getattr(r, fn)()
    return out.reset_index(level=list(range(len(keys))), drop=True).reindex(s.index)


def _roll(d: pd.DataFrame, col: str, by: str = "player_id") -> dict[str, pd.Series]:
    """Rolling means, spread and an exponentially weighted mean of `col`, all on the previous games only."""
    s = d.groupby(by, sort=False)[col].shift(1)
    out = {f"{col}_avg{w}": _g(s, d[by], "roll", w) for w in WINDOWS}
    out[f"{col}_std10"] = _g(s, d[by], "roll", 10, 3, "std")
    out[f"{col}_ewm"] = _g(s, d[by], "ewm", EWM_HALFLIFE)
    out[f"{col}_season"] = _g(s, [d[by], d["season"]], "exp")
    return out


def _team_games(d: pd.DataFrame, stats: list[str]) -> pd.DataFrame:
    """One row per team-game with what the team did and what it allowed, each as a prior-games rolling mean."""
    sums = stats + ["minutes"] + [c for c in ("fga", "fta", "tov", "oreb") if c in d]
    gb = d.groupby(["game_id", "game_date", "team", "opponent"], sort=False)
    t = gb[sums].sum(min_count=1).join(gb[["team_score", "opp_score"]].first()).reset_index()
    t["poss"] = (t.fga + 0.44 * t.fta - t.oreb + t.tov) if "fga" in t else t.minutes   # NFL: counted touches and targets
    o = t[["game_id", "team", "poss", "team_score"] + stats].rename(
        columns={"team": "opponent", "poss": "opp_poss", "team_score": "allowed_score", **{s: f"allowed_{s}" for s in stats}})
    t = t.merge(o, on=["game_id", "opponent"], how="left").sort_values(["team", "game_date", "game_id"]).reset_index(drop=True)
    g = t.groupby("team", sort=False)
    prior = lambda c: _g(g[c].shift(1), t.team, "roll", 10, 2)
    out = t[["game_id", "team"]].copy()
    out["team_pace10"] = prior("poss")
    out["team_score10"] = prior("team_score")
    out["team_allowed_score10"] = prior("allowed_score")
    out["team_allowed_poss10"] = prior("opp_poss")
    for s in stats:
        out[f"team_allowed_{s}10"] = prior(f"allowed_{s}")
    out["team_games"] = g.cumcount().astype(float)
    out["team_rest"] = g.game_date.diff().dt.days
    return out


def _allowed_by_position(d: pd.DataFrame, stats: list[str]) -> pd.DataFrame:
    """What each defence has given up to each position per game, as a prior-games rolling mean (defence vs position)."""
    p = d.groupby(["game_id", "game_date", "opponent", "position"], sort=False)[stats].sum(min_count=1).reset_index()
    p = p.sort_values(["opponent", "position", "game_date", "game_id"]).reset_index(drop=True)
    g = p.groupby(["opponent", "position"], sort=False)
    out = p[["game_id", "opponent", "position"]].copy()
    for s in stats:
        out[f"dvp_{s}10"] = _g(g[s].shift(1), [p.opponent, p.position], "roll", 10, 3)
    return out


def build_features(logs: pd.DataFrame, sport: str, availability: pd.DataFrame | None = None) -> pd.DataFrame:
    """Features for every row of `logs` (canonical schema). Rows may have missing stats (upcoming games).

    availability: optional pre-game injury list with columns game_date, name_key, status. It adds `team_out_minutes`:
    the usual minutes of teammates listed out or doubtful, i.e. the workload that has to go somewhere."""
    stats = list(STATS[sport])
    rate = [c for c in (NBA_RATE if sport == "nba" else NFL_RATE) if c in logs]
    d = logs.sort_values(["player_id", "game_date", "game_id"], kind="stable").reset_index(drop=True)
    f = {}
    for c in stats + ["minutes"] + rate:
        f.update(_roll(d, c))
    g = d.groupby("player_id", sort=False)
    f["games_played"] = g.cumcount().astype(float)
    f["days_rest"] = g.game_date.diff().dt.days.clip(upper=30)
    f["b2b"] = (f["days_rest"] == 1).astype(float)
    f["started_avg5"] = _g(g.started.shift(1).astype(float), d.player_id, "roll", 5)
    f["is_home"] = d.home.astype(float)
    X = pd.concat([d, pd.DataFrame(f, index=d.index)], axis=1)
    mins = X.minutes_avg10.where(X.minutes_avg10 > 0)
    for s in stats:
        X[f"{s}_per_min10"] = X[f"{s}_avg10"] / mins
        X[f"{s}_trend"] = X[f"{s}_avg5"] - X[f"{s}_season"]
    X["minutes_trend"] = X.minutes_avg5 - X.minutes_season
    if sport == "nba":
        X["usage10"] = (X.fga_avg10 + 0.44 * X.fta_avg10 + X.tov_avg10) / mins

    tg = _team_games(d, stats)
    X = X.merge(tg, on=["game_id", "team"], how="left")
    opp = tg.rename(columns={"team": "opponent", **{c: "opp_" + c[5:] for c in tg.columns if c.startswith("team_")}})
    X = X.merge(opp, on=["game_id", "opponent"], how="left")
    X = X.merge(_allowed_by_position(d, stats), on=["game_id", "opponent", "position"], how="left")
    X["pace_exp"] = (X.team_pace10 + X.opp_pace10) / 2
    X["team_share_pts"] = X[f"{stats[0]}_avg10"] / X.team_score10.where(X.team_score10 > 0)

    for c in ("spread", "total"):                                       # the market's own pre-game lines, when the loader has them
        X[c] = pd.to_numeric(X[c], errors="coerce") if c in X else np.nan
    X["implied_team_total"] = X.total / 2 + X.spread / 2

    X["team_out_minutes"] = 0.0
    if availability is not None and len(availability):
        a = availability[availability.status.isin(["out", "doubtful"])][["game_date", "name_key"]].drop_duplicates()
        # a listed player's usual minutes and team = his own latest row from an EARLIER date
        a["game_date"] = pd.to_datetime(a.game_date).astype("datetime64[ns]")
        usual = X[["name_key", "team", "game_date", "minutes_avg10"]].dropna(subset=["minutes_avg10"]).copy()
        usual["game_date"] = usual.game_date.astype("datetime64[ns]")
        prior = pd.merge_asof(a.sort_values("game_date"), usual.sort_values("game_date"), on="game_date", by="name_key",
                              allow_exact_matches=False).dropna(subset=["team"])
        out_min = prior.groupby(["game_date", "team"]).minutes_avg10.sum().rename("out_min").reset_index()
        X["_d"] = X.game_date.astype("datetime64[ns]")
        X = X.merge(out_min.rename(columns={"game_date": "_d"}), on=["_d", "team"], how="left")
        X["team_out_minutes"] = X.out_min.fillna(0.0)
        X = X.drop(columns=["out_min", "_d"])
    return X.sort_values(["game_date", "game_id", "team", "player_id"], kind="stable").reset_index(drop=True)


def feature_columns(X: pd.DataFrame, sport: str) -> list[str]:
    """The model inputs: everything the pipeline added, never a same-game stat."""
    raw = set(META) | set(STATS[sport]) | {"minutes", "started", "team_score", "opp_score", "week", "pass_td"} | set(NBA_RATE) | set(NFL_RATE) | {"oreb"}
    return [c for c in X.columns if c not in raw and pd.api.types.is_numeric_dtype(X[c])]


def add_upcoming(logs: pd.DataFrame, slate: pd.DataFrame) -> pd.DataFrame:
    """Append one row per player expected in an upcoming game (stats missing), so features come out of the same pipeline.

    slate: columns game_id, game_date, team, opponent, home and optionally spread / total. Each team's players are those
    who appeared in its last five games."""
    recent = logs.sort_values("game_date").groupby("team").game_id.apply(lambda s: set(s.drop_duplicates().tail(5)))
    rows = []
    for g in slate.itertuples(index=False):
        ids = recent.get(g.team, set())
        roster = logs[(logs.team == g.team) & logs.game_id.isin(ids)].sort_values("game_date").drop_duplicates("player_id", keep="last")
        for p in roster.itertuples(index=False):
            r = {c: np.nan for c in logs.columns}
            r.update(sport=p.sport, season=p.season, game_id=g.game_id, game_date=pd.Timestamp(g.game_date), team=g.team,
                     opponent=g.opponent, home=int(g.home), player_id=p.player_id, player=p.player, name_key=p.name_key,
                     position=p.position, started=p.started)
            for c in ("spread", "total", "week"):
                if c in logs.columns and hasattr(g, c):
                    r[c] = getattr(g, c)
            rows.append(r)
    if not rows:
        return logs.copy()
    up = pd.DataFrame(rows).astype({c: logs[c].dtype for c in ("home", "started") if c in logs}, errors="ignore")
    return pd.concat([logs, up], ignore_index=True)
