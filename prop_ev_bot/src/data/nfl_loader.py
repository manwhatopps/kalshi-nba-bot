"""NFL player game logs in the canonical schema, from nflverse release files (the data behind `nfl_data_py`).

`nfl_data_py` is tried first when installed; otherwise the same parquet files are read straight from the nflverse
GitHub releases, which needs no extra package.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .common import cached, norm_name, team_code

REL = "https://github.com/nflverse/nflverse-data/releases/download/{tag}/{name}.parquet"
COLS = ["sport", "season", "week", "game_id", "game_date", "team", "opponent", "home", "player_id", "player", "name_key", "position",
        "started", "minutes", "pass_yds", "rush_yds", "rec_yds", "rec", "td", "pass_att", "carries", "targets", "pass_td",
        "team_score", "opp_score", "spread", "total"]
KEEP_POS = {"QB", "RB", "WR", "TE", "FB"}


def current_season(today: dt.date | None = None) -> int:
    today = today or dt.date.today()
    return today.year if today.month >= 8 else today.year - 1


def schedule(fresh_h: float = 12) -> pd.DataFrame:
    g = pd.read_parquet(cached(REL.format(tag="schedules", name="games"), "nfl_games.parquet", max_age_h=fresh_h))
    g = g.copy()
    g["game_date"] = pd.to_datetime(g.gameday).dt.normalize()
    for c in ("home_team", "away_team"):
        g[c] = g[c].map(lambda t: team_code("nfl", t))
    return g[["game_id", "season", "week", "game_date", "home_team", "away_team", "home_score", "away_score", "spread_line", "total_line"]]


def _weekly(season: int, fresh_h: float) -> pd.DataFrame:
    try:
        import nfl_data_py as nfl                                            # optional dependency
        return nfl.import_weekly_data([season])
    except Exception:
        f = cached(REL.format(tag="stats_player", name=f"stats_player_week_{season}"), f"nfl_stats_player_week_{season}.parquet",
                   max_age_h=fresh_h if season >= current_season() else 1e9)
        return pd.read_parquet(f)


def load_logs(seasons=None, fresh_h: float = 12) -> pd.DataFrame:
    now = current_season()
    seasons = list(seasons or (now - 2, now - 1, now))
    g = schedule(fresh_h)
    parts = []
    for s in seasons:
        try:
            w = _weekly(s, fresh_h)
        except Exception:
            continue
        w = w[w.position.isin(KEEP_POS)].copy()
        team = w["team"] if "team" in w else w["recent_team"]
        f = lambda c: pd.to_numeric(w[c], errors="coerce").fillna(0.0) if c in w else 0.0
        o = pd.DataFrame({
            "sport": "nfl", "season": int(s), "week": w.week.astype(int), "team": team.map(lambda t: team_code("nfl", t)),
            "opponent": w.opponent_team.map(lambda t: team_code("nfl", t)), "player_id": w.player_id.astype(str),
            "player": w.player_display_name, "name_key": w.player_display_name.map(norm_name), "position": w.position,
            "pass_yds": f("passing_yards"), "rush_yds": f("rushing_yards"), "rec_yds": f("receiving_yards"), "rec": f("receptions"),
            "td": f("rushing_tds") + f("receiving_tds"), "pass_att": f("attempts"), "carries": f("carries"), "targets": f("targets"),
            "pass_td": f("passing_tds")})
        parts.append(o)
    if not parts:
        raise RuntimeError("no NFL player stats could be loaded")
    d = pd.concat(parts, ignore_index=True)
    h = g.rename(columns={"home_team": "team", "away_team": "opponent", "home_score": "team_score", "away_score": "opp_score"}).assign(home=1)
    a = g.rename(columns={"away_team": "team", "home_team": "opponent", "away_score": "team_score", "home_score": "opp_score"}).assign(home=0)
    h["spread"], a["spread"] = h.spread_line, -a.spread_line              # nflverse: positive spread_line = home favoured
    sides = pd.concat([h, a], ignore_index=True).rename(columns={"total_line": "total"})
    d = d.merge(sides[["season", "week", "team", "game_id", "game_date", "home", "team_score", "opp_score", "spread", "total"]],
                on=["season", "week", "team"], how="inner")
    d["minutes"] = d.pass_att + d.carries + d.targets                    # touches + targets: the workload stand-in for minutes
    d["started"] = 0
    d = d[d.minutes > 0]
    return d[COLS].drop_duplicates(["game_id", "player_id"]).sort_values(["game_date", "game_id", "team", "player_id"]).reset_index(drop=True)


def injury_report(season: int | None = None, week: int | None = None) -> pd.DataFrame:
    """Latest nflverse injury report rows: name_key, team, status (out / doubtful / questionable)."""
    season = season or current_season()
    try:
        r = pd.read_parquet(cached(REL.format(tag="injuries", name=f"injuries_{season}"), f"nfl_injuries_{season}.parquet", max_age_h=6))
    except Exception:
        return pd.DataFrame(columns=["name_key", "player", "team", "status", "note"])
    r = r[r.week == (week or r.week.max())]
    return pd.DataFrame({"name_key": r.full_name.map(norm_name), "player": r.full_name, "team": r.team.map(lambda t: team_code("nfl", t)),
                         "status": r.report_status.fillna("").str.lower(), "note": r.report_primary_injury.fillna("")}).query("status != ''")
