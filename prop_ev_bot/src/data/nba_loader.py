"""NBA player game logs, one row per player-game, in the canonical schema the feature pipeline expects.

Sources, in order: the open ESPN box scores published by sportsdataverse (GitHub release files, MIT), then
`nba_api` (stats.nba.com: works from a home connection, blocked from most cloud addresses). Both give the same
columns here, so everything downstream is source-independent.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .common import NBA_TEAMS, cached, norm_name, team_code

SDV = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/{tag}/{name}.parquet"
INJURIES = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
COLS = ["sport", "season", "game_id", "game_date", "team", "opponent", "home", "player_id", "player", "name_key", "position",
        "started", "minutes", "pts", "reb", "ast", "fg3m", "pra", "fga", "fta", "fg3a", "tov", "oreb", "team_score", "opp_score"]


def current_season(today: dt.date | None = None) -> int:
    """Season is named by the year it ends in (2026-27 -> 2027)."""
    today = today or dt.date.today()
    return today.year + 1 if today.month >= 10 else today.year


def _from_espn(d: pd.DataFrame) -> pd.DataFrame:
    d = d[d.season_type.isin([2, 3, 5]) & ~d.did_not_play.fillna(False).astype(bool) & (pd.to_numeric(d.minutes, errors="coerce") > 0)].copy()
    num = lambda c: pd.to_numeric(d[c], errors="coerce").fillna(0.0)
    o = pd.DataFrame({
        "sport": "nba", "season": d.season.astype(int), "game_id": d.game_id.astype(str),
        "game_date": pd.to_datetime(d.game_date).dt.normalize(),
        "team": d.team_abbreviation.map(lambda t: team_code("nba", t)), "opponent": d.opponent_team_abbreviation.map(lambda t: team_code("nba", t)),
        "home": (d.home_away == "home").astype(int), "player_id": d.athlete_id.astype(str), "player": d.athlete_display_name,
        "name_key": d.athlete_display_name.map(norm_name), "position": d.athlete_position_abbreviation.fillna("F").str[:1],
        "started": d.starter.fillna(False).astype(int), "minutes": num("minutes"), "pts": num("points"), "reb": num("rebounds"),
        "ast": num("assists"), "fg3m": num("three_point_field_goals_made"), "fga": num("field_goals_attempted"),
        "fta": num("free_throws_attempted"), "fg3a": num("three_point_field_goals_attempted"), "tov": num("turnovers"),
        "oreb": num("offensive_rebounds"), "team_score": num("team_score"), "opp_score": num("opponent_team_score")})
    o["pra"] = o.pts + o.reb + o.ast
    return o[COLS]


def _from_nba_api(season: int) -> pd.DataFrame:
    from nba_api.stats.endpoints import playergamelogs                      # optional dependency
    label = f"{season - 1}-{str(season)[2:]}"
    d = playergamelogs.PlayerGameLogs(season_nullable=label, season_type_nullable="Regular Season", timeout=30).get_data_frames()[0]
    d = d[d.MIN > 0].copy()
    opp = d.MATCHUP.str.split().str[-1]
    pts = d.groupby(["GAME_ID", "TEAM_ABBREVIATION"]).PTS.transform("sum")
    tot = d.groupby("GAME_ID").PTS.transform("sum")
    o = pd.DataFrame({
        "sport": "nba", "season": season, "game_id": d.GAME_ID.astype(str), "game_date": pd.to_datetime(d.GAME_DATE).dt.normalize(),
        "team": d.TEAM_ABBREVIATION, "opponent": opp, "home": d.MATCHUP.str.contains(" vs. ").astype(int),
        "player_id": d.PLAYER_ID.astype(str), "player": d.PLAYER_NAME, "name_key": d.PLAYER_NAME.map(norm_name), "position": "F",
        "started": 0, "minutes": d.MIN.astype(float), "pts": d.PTS, "reb": d.REB, "ast": d.AST, "fg3m": d.FG3M, "fga": d.FGA,
        "fta": d.FTA, "fg3a": d.FG3A, "tov": d.TOV, "oreb": d.OREB, "team_score": pts, "opp_score": tot - pts}).astype({"pts": float})
    o["pra"] = o.pts + o.reb + o.ast
    return o[COLS]


def load_logs(seasons=None, source: str = "auto", fresh_h: float = 6) -> pd.DataFrame:
    """Player game logs for the given seasons (default: the last three). The current season is re-downloaded when the
    cached copy is older than `fresh_h` hours; finished seasons are kept."""
    now = current_season()
    seasons = list(seasons or (now - 2, now - 1, now))
    parts = []
    for s in seasons:
        got = None
        if source in ("auto", "sdv"):
            try:
                f = cached(SDV.format(tag="espn_nba_player_boxscores", name=f"player_box_{s}"), f"nba_player_box_{s}.parquet",
                           max_age_h=fresh_h if s >= now else 1e9)
                got = _from_espn(pd.read_parquet(f))
            except Exception:
                if source == "sdv":
                    raise
        if got is None and source in ("auto", "nba_api"):
            got = _from_nba_api(s)
        if got is not None:
            parts.append(got)
    if not parts:
        raise RuntimeError("no NBA game logs could be loaded")
    d = pd.concat(parts, ignore_index=True).drop_duplicates(["game_id", "player_id"])
    d = d[d.team.isin(NBA_TEAMS) & d.opponent.isin(NBA_TEAMS)]             # drops All-Star and exhibition sides
    return d.sort_values(["game_date", "game_id", "team", "player_id"]).reset_index(drop=True)


def injury_report(timeout: float = 20) -> pd.DataFrame:
    """Today's injury list (ESPN): name_key, team, status in out / doubtful / questionable / probable. Empty on failure:
    the caller must then treat availability as unknown, not as healthy."""
    import httpx
    rows = []
    try:
        j = httpx.get(INJURIES, timeout=timeout).json()
        for t in j.get("injuries", []):
            for it in t.get("injuries", []):
                st = str(it.get("status", "")).lower()
                tag = "out" if "out" in st else "doubtful" if "doubt" in st else "questionable" if ("quest" in st or "day" in st) else "probable" if "prob" in st else st
                a = it.get("athlete", {})
                rows.append(dict(name_key=norm_name(a.get("displayName")), player=a.get("displayName"),
                                 team=team_code("nba", (a.get("team") or {}).get("abbreviation", "")), status=tag,
                                 note=it.get("shortComment", "")))
    except Exception:
        pass
    return pd.DataFrame(rows, columns=["name_key", "player", "team", "status", "note"])


def historical_injuries(seasons, cut_hour: int = 17) -> pd.DataFrame:
    """Official NBA injury reports as they stood at `cut_hour` ET on game day: game_date, name_key, status.
    Used only as a pre-game fact (who was listed out before tip-off), never the box score of the game itself."""
    parts = []
    for s in seasons:
        try:
            f = cached(SDV.format(tag="nba_stats_injury_report", name=f"injury_report_{s}"), f"nba_injury_report_{s}.parquet")
            parts.append(pd.read_parquet(f))
        except Exception:
            continue
    if not parts:
        return pd.DataFrame(columns=["game_date", "name_key", "status"])
    r = pd.concat(parts, ignore_index=True).dropna(subset=["report_player_name", "current_status"])
    r["game_date"] = pd.to_datetime(r.game_date).dt.normalize()
    r["report_datetime"] = pd.to_datetime(r.report_datetime)
    r = r[r.report_datetime <= r.game_date + pd.Timedelta(hours=cut_hour)]
    r = r.sort_values("report_datetime").drop_duplicates(["game_date", "report_player_name"], keep="last")
    nm = r.report_player_name.astype(str).map(lambda s: " ".join(reversed([p.strip() for p in s.split(",", 1)])))
    return pd.DataFrame({"game_date": r.game_date.values, "name_key": nm.map(norm_name).values,
                         "status": r.current_status.str.lower().values})


def synthetic_logs(n_players: int = 60, n_games: int = 60, seed: int = 0) -> pd.DataFrame:
    """Made-up logs with the real schema, for tests and for running the pipeline offline. Never used for a decision."""
    rng = np.random.default_rng(seed)
    teams = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    per = n_players // len(teams)
    skill = rng.gamma(4.0, 3.0, n_players) + 4
    rows, start = [], pd.Timestamp("2025-10-20")
    for g in range(n_games):
        order = list(rng.permutation(len(teams)))
        for a, h in zip(order[0::2], order[1::2]):
            gid = f"G{g:03d}{teams[a]}{teams[h]}"
            sc = {a: rng.integers(95, 125), h: rng.integers(95, 125)}
            for t, o, home in ((a, h, 0), (h, a, 1)):
                for k in range(per):
                    p = t * per + k
                    if rng.random() < 0.08:
                        continue
                    mins = float(np.clip(rng.normal(18 + skill[p], 4), 4, 44))
                    pts = float(rng.poisson(skill[p] * mins / 30))
                    reb, ast = float(rng.poisson(0.18 * mins)), float(rng.poisson(0.12 * mins))
                    fg3 = float(rng.poisson(0.05 * mins))
                    rows.append(dict(sport="nba", season=2026, game_id=gid, game_date=start + pd.Timedelta(days=2 * g), team=teams[t],
                                     opponent=teams[o], home=home, player_id=str(1000 + p), player=f"Player {p}", name_key=f"player {p}",
                                     position="GFC"[p % 3], started=int(k < 5), minutes=mins, pts=pts, reb=reb, ast=ast, fg3m=fg3,
                                     pra=pts + reb + ast, fga=pts / 1.1 + 1, fta=pts / 6, fg3a=fg3 * 2.7, tov=float(rng.poisson(1.2)),
                                     oreb=float(rng.poisson(0.8)), team_score=float(sc[t]), opp_score=float(sc[o])))
    return pd.DataFrame(rows)[COLS]
