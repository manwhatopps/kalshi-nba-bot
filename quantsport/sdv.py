"""Open data from the sportsdataverse release library on GitHub (MIT licence; data files are downloaded at run time
and never committed).

https://github.com/sportsdataverse/sportsdataverse-data publishes one parquet file per league, table and season as
release assets. What this project uses, and what else is there for later:

  used     nba_stats_injury_report   the official NBA injury report, every hourly edition, three seasons: lets the NBA
                                     model be tested with availability exactly as it was known before each game
  tested   nba_player_impact         season player ratings (RAPM, BPM, SPM, a projected rating): did not improve on our
                                     own box-score value as a prior (docs/MODEL_RESEARCH.md)
  not yet  espn_nba_pbp, nba_stats_game_lineups, espn_nba_depthcharts, nfl_ratings_weekly, nfl_espn_qbr,
           espn_nfl_depthcharts, espn_nfl_injuries, espn_cfb_betting

Files are treated as untrusted data: only read as parquet tables.
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from bot import config as botcfg

BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/{tag}/{name}.parquet"
DIR = botcfg.DATA_DIR / "ext" / "sdv"
STATUSES = ("Out", "Doubtful", "Questionable", "Probable", "Available")


def get(tag: str, name: str, max_age_h: float = 1e9) -> pd.DataFrame:
    DIR.mkdir(parents=True, exist_ok=True)
    f = DIR / f"{tag}__{name}.parquet"
    if not f.exists() or (time.time() - f.stat().st_mtime) > max_age_h * 3600:
        r = requests.get(BASE.format(tag=tag, name=name), timeout=300)
        r.raise_for_status()
        f.write_bytes(r.content)
    return pd.read_parquet(f)


def injury_reports(seasons=(2025, 2026, 2027), cut_hour: int = 17, fresh_h: float = 12) -> pd.DataFrame:
    """One row per player and game day: his status on the last official report issued before `cut_hour` Eastern on the
    day of the game (5pm is when our daily run happens). Columns: gd, pid, status."""
    parts = []
    for y in seasons:
        try:
            parts.append(get("nba_stats_injury_report", f"injury_report_{y}", fresh_h if y == max(seasons) else 1e9))
        except Exception as e:
            print(f"  ! injury report {y} unavailable: {str(e)[:80]}")
    if not parts:
        return pd.DataFrame(columns=["gd", "pid", "status"])
    R = pd.concat(parts, ignore_index=True)
    R = R[R.person_id.notna() & R.current_status.isin(STATUSES)]
    gd, rd = pd.to_datetime(R.game_date), pd.to_datetime(R.report_datetime)
    ok = (rd.dt.normalize() < gd) | ((rd.dt.normalize() == gd) & (rd.dt.hour < cut_hour))
    R = R[ok].assign(gd=gd[ok], rd=rd[ok], pid=R.person_id[ok].astype(int))
    last = R.sort_values("rd").groupby(["gd", "pid"]).tail(1)
    return last[["gd", "pid", "current_status"]].rename(columns={"current_status": "status"}).reset_index(drop=True)


def play_rates(rep: pd.DataFrame, logs: pd.DataFrame) -> dict:
    """How often a player with each 5pm status went on to play, measured on our own box scores."""
    played = logs[logs.minutes > 0][["game_date", "player_id"]].rename(columns={"game_date": "gd", "player_id": "pid"}).assign(played=1.0)
    m = rep.merge(played, on=["gd", "pid"], how="left")
    g = m.groupby("status").played.agg(lambda s: float(s.notna().mean()))
    n = m.groupby("status").size()
    return {k: dict(rate=float(g[k]), n=int(n[k])) for k in g.index}
