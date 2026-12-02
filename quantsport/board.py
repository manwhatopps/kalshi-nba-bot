"""The game board: every game with our projected score next to Kalshi's own line, a matchup page per game, and a
record that only counts projections saved before kickoff.

Where each number comes from:
  projected score   the points-based team rating model (`models/ratings.py`): margin = rating difference + home
                    advantage, total = league base + both teams' scoring tendencies. home = (total + margin) / 2.
  Kalshi's line     read off Kalshi's own markets: the winner price is the win chance; the margin and total are where
                    the ladder of "wins by over X" / "over X points" prices crosses 50%.
  team profiles     NFL only, from nflverse play-by-play (EPA, success rate, explosive plays, sacks, third down, red
                    zone, points per drive, neutral pass rate and tempo, week-by-week net EPA). They describe the
                    matchup; they do not produce the projected score.
  the record        `board_picks` in data/quantsport.db: one row per game per run, written only while the game has not
                    started. The last row before kickoff is the locked pick, and only locked picks are graded.
                    The season-long walk-forward test of the same model is shown separately and labelled as a backtest.

The rating model has not beaten Kalshi's price on any market type (FINDINGS 23-24). The board says so on every page:
it is a research view of each game, not a list of bets.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from bot import config as botcfg

from . import gamedata as G
from . import store

OUT = botcfg.DATA_DIR / "board"
SEASON_START = {"NFL": "2026-08-01", "NCAAF": "2026-08-01", "NBA": "2026-10-01"}
NFL_NAMES = {"ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens", "BUF": "Buffalo Bills", "CAR": "Carolina Panthers",
             "CHI": "Chicago Bears", "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys", "DEN": "Denver Broncos",
             "DET": "Detroit Lions", "GB": "Green Bay Packers", "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
             "KC": "Kansas City Chiefs", "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers", "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins",
             "MIN": "Minnesota Vikings", "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants", "NYJ": "New York Jets",
             "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers", "SEA": "Seattle Seahawks", "SF": "San Francisco 49ers",
             "TB": "Tampa Bay Buccaneers", "TEN": "Tennessee Titans", "WAS": "Washington Commanders"}
NBA_NAMES = {"ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets", "CHA": "Charlotte Hornets", "CHI": "Chicago Bulls",
             "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets", "DET": "Detroit Pistons", "GSW": "Golden State Warriors",
             "HOU": "Houston Rockets", "IND": "Indiana Pacers", "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies",
             "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves", "NOP": "New Orleans Pelicans", "NYK": "New York Knicks",
             "OKC": "Oklahoma City Thunder", "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns", "POR": "Portland Trail Blazers",
             "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs", "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS board_picks(game_key TEXT, sport TEXT, recorded_at TEXT, start TEXT, home TEXT, away TEXT, neutral INT,
  proj_home REAL, proj_away REAL, mu REAL, total REAL, sigma REAL, p_home REAL, mkt_p_home REAL, mkt_margin REAL, mkt_total REAL,
  model_version TEXT, PRIMARY KEY(game_key, recorded_at));
"""


def name_of(sport: str, team: str) -> str:
    return (NFL_NAMES if sport == "NFL" else NBA_NAMES if sport == "NBA" else {}).get(team, team)


# ---------------------------------------------------------------- Kalshi's own line
def crossing(points: list[tuple[float, float]], level: float = 0.5) -> float | None:
    """Where a falling ladder of (line, chance of finishing over the line) crosses `level`, by straight-line
    interpolation between the two rungs either side. None if the ladder never brackets the level."""
    pts = sorted({(float(x), float(p)) for x, p in points if p == p and x == x})
    if len(pts) < 2:
        return None
    for (x0, p0), (x1, p1) in zip(pts, pts[1:]):
        if (p0 - level) * (p1 - level) <= 0 and p0 != p1:
            return x0 + (p0 - level) * (x1 - x0) / (p0 - p1)
    return None


def market_line(g: pd.DataFrame, home_code: str) -> dict:
    """Kalshi's implied home win chance, home margin and total for one game, from the YES mids of its markets.
    `g` needs kind, side, team_code, line, mid."""
    y = g[g.side == "yes"]
    w = y[(y.kind == "winner") & (y.team_code == home_code)]
    p_home = float(w.mid.iloc[0]) if len(w) else None
    pts = [(0.0, p_home)] if p_home is not None else []
    for r in y[y.kind == "spread"].itertuples():
        if r.line != r.line:
            continue
        pts.append((r.line, r.mid) if r.team_code == home_code else (-r.line, 1 - r.mid))      # chance the home side wins by more than x
    tot = [(r.line, r.mid) for r in y[y.kind == "total"].itertuples() if r.line == r.line]
    return dict(p_home=p_home, margin=crossing(pts), total=crossing(tot))


# ---------------------------------------------------------------- the ledger
def snapshot(e: pd.DataFrame, con=None) -> int:
    """Save this run's projection and Kalshi line for every identified game that has not started. Called from the
    daily pipeline with the estimate table (its attrs carry the team identification and the rating predictions)."""
    from . import MODEL_VERSION
    teams, preds = e.attrs.get("teams", {}), e.attrs.get("preds", {})
    if not teams:
        return 0
    con = con or store.connect()
    con.executescript(SCHEMA)
    now = pd.Timestamp.now(tz="UTC")
    eff = nfl_reasons(refresh=True) if (e.sport == "NFL").any() else {}
    nba = nba_reasons([(home, away) for key, (away, home, _) in teams.items() if key.startswith("NBA:")], refresh=True) if (e.sport == "NBA").any() else {}
    n = 0
    for key, g in e[e.game_key.isin(list(teams))].groupby("game_key"):
        P = preds.get(key)
        start = pd.to_datetime(g.start.iloc[0], utc=True)
        if P is None or start <= now:
            continue
        away, home, codes = teams[key]
        home_code = next(c for c, nm in codes.items() if nm == home)
        m = market_line(g, home_code)
        mu, total, sigma, p_home, version = P.mu, P.total, P.sigma, P.p_win(True), MODEL_VERSION
        x = (eff if g.sport.iloc[0] == "NFL" else nba if g.sport.iloc[0] == "NBA" else {}).get(f"{home}|{away}")
        if x:                                           # NFL and NBA: the models that can say why (models/nfl_eff.py, models/nba_eff.py)
            mu, total, sigma, p_home, version = x["mu"], x["total"], x["sigma"], x["p_home"], x["version"]
        con.execute("INSERT OR REPLACE INTO board_picks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (key, g.sport.iloc[0], now.isoformat(timespec="seconds"), start.isoformat(timespec="seconds"), home, away, 0,
                     (total + mu) / 2, (total - mu) / 2, mu, total, sigma, p_home, m["p_home"], m["margin"], m["total"], version))
        n += 1
    con.commit()
    return n


def nfl_reasons(refresh: bool = False) -> dict:
    """{'HOME|AWAY': this week's efficiency-model projection with its named parts}, cached in data/board/nfl_reasons.json."""
    f = OUT / "nfl_reasons.json"
    if not refresh and f.exists():
        return json.loads(f.read_text())
    try:
        from .models import nfl_eff
        up = nfl_eff.upcoming()
        out = {f"{h}|{a}": {k: v for k, v in p.items() if k != "units"} | dict(version=nfl_eff.VERSION) for (h, a), p in up["games"].items()}
        OUT.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(out))
        return out
    except Exception as ex:
        print(f"  ! NFL efficiency model unavailable: {str(ex)[:120]}")
        return json.loads(f.read_text()) if f.exists() else {}


def nba_reasons(games: list | None = None, refresh: bool = False) -> dict:
    """{'HOME|AWAY': tonight's NBA projection with its named parts}, cached in data/board/nba_reasons.json."""
    f = OUT / "nba_reasons.json"
    if not refresh and f.exists():
        return json.loads(f.read_text())
    try:
        from .models import nba_eff
        out = nba_eff.upcoming(games or [])
        OUT.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(out))
        return out
    except Exception as ex:
        print(f"  ! NBA model unavailable: {str(ex)[:120]}")
        return json.loads(f.read_text()) if f.exists() else {}


def why(sport: str, r, R, eff: dict, saved: dict, bt_score: dict) -> dict:
    """How this game's pick was made, in the order it was made: the model's number and its parts, Kalshi's number, how
    disagreements of this size have gone before, and so which number the pick follows."""
    home, away = r.home, r.away
    x = eff.get(f"{home}|{away}") if sport in ("NFL", "NBA") else None
    if x:
        parts = sorted(x["parts"], key=lambda p_: -abs(p_["pts"]))
        model = "play-by-play efficiency model" if sport == "NFL" else "team efficiency, players available and results"
        notes = list(x.get("flags", []))
        if sport == "NBA" and x.get("log_through"):
            notes.append(f"Box scores read through {x['log_through']}; availability from tonight's injury report")
        qbs = [f"{tm}: {q}" for tm, q in ((away, x.get("qb_away")), (home, x.get("qb_home"))) if q]
        if qbs:
            notes.insert(0, "Quarterbacks projected to start: " + "; ".join(qbs))
        rd = x.get("rest_days")
        if rd and rd[0] != rd[1]:
            notes.append(f"Rest: {home} {rd[0]} days, {away} {rd[1]} days")
    else:
        hfa = float(R.p["hfa"]) if R else 0.0
        gap_r = (R.r.get(home, 0.0) - R.r.get(away, 0.0)) if R else 0.0
        parts = [dict(label=f"Team ratings: {home} {R.r.get(home, 0.0):+.1f}, {away} {R.r.get(away, 0.0):+.1f}", pts=float(gap_r)), dict(label="Home advantage", pts=hfa)] if R else []
        model, notes = "points-rating model (final scores only)", []
    gap = None if r.mkt_margin != r.mkt_margin or r.mkt_margin is None else float(r.mu - r.mkt_margin)
    w = 0.0
    hist = None
    if sport in ("NFL", "NBA") and saved:
        from .models import nfl_eff
        w = nfl_eff.blend_weight(saved)
        if gap is not None:
            hist = next((g for g in saved.get("gaps", []) if g["lo"] <= abs(gap) < g["hi"]), None)
    has_line = gap is not None
    pick_mu = (r.mkt_margin + w * gap) if has_line else float(r.mu)
    p_pick = r.mkt_p_home if (r.mkt_p_home == r.mkt_p_home and r.mkt_p_home is not None) else r.p_home
    side = home if pick_mu > 0 else away
    conf = p_pick if pick_mu > 0 else 1 - p_pick
    if not has_line:
        basis = "Kalshi has no margin line for this game, so the pick is the model's own number."
    elif abs(gap) < 1.5:
        basis = f"The model and Kalshi are within {abs(gap):.1f} points of each other, so they are saying the same thing."
    else:
        lean = home if gap > 0 else away
        if hist and hist.get("n"):
            rng = f"{hist['lo']:g} to {hist['hi']:g}" if hist["hi"] < 90 else f"{hist['lo']:g} or more"
            past = (f"In {hist['n']} past games where this model and {'the betting line' if sport == 'NFL' else 'Kalshi'} were {rng} points apart, the result fell on the model's side "
                    f"{hist['model_side']} times ({hist['share']:.0%}).")
        elif bt_score.get("ats_n"):
            past = (f"This season, in {bt_score['ats_n']} games where the model and Kalshi differed by a point or more, the result fell on the model's side "
                    f"{bt_score['ats_w']} times ({bt_score['ats_w'] / bt_score['ats_n']:.0%}).")
        else:
            past = "There is no record yet of how gaps like this have gone."
        basis = (f"The model is {abs(gap):.1f} points more on {lean} than Kalshi. {past} "
                 + ("That is not better than a coin flip, so the pick stays with Kalshi's line and the gap is treated as something the model cannot see."
                    if w == 0 else f"The model has earned a weight of {w:.2f}, so the pick moves that share of the way."))
    return dict(model=model, parts=[dict(label=p_["label"], pts=round(p_["pts"], 2)) for p_ in parts], notes=notes, gap=(None if gap is None else round(gap, 1)),
                weight=w, follows=("Kalshi's line" if has_line and w == 0 else "the model" if not has_line else "a blend"),
                pick_side=side, pick_margin=round(abs(pick_mu), 1), pick_conf=round(float(conf), 3), basis=basis)


def picks(con=None) -> pd.DataFrame:
    """One row per game: the latest projection, the first one, when it locked (kickoff passed) and how many times it moved."""
    con = con or store.connect()
    con.executescript(SCHEMA)
    d = store.frame(con, "SELECT * FROM board_picks ORDER BY game_key, recorded_at")
    if d.empty:
        return d
    last = d.groupby("game_key").tail(1).set_index("game_key")
    first = d.groupby("game_key").head(1).set_index("game_key")
    last["first_recorded"], last["first_mu"] = first.recorded_at, first.mu
    last["revisions"] = d.groupby("game_key").size()
    last["locked"] = pd.to_datetime(last.start, utc=True) <= pd.Timestamp.now(tz="UTC")
    return last.reset_index()


def grade(p: pd.DataFrame) -> pd.DataFrame:
    """Attach final scores to locked picks (matched on teams and date) and score them."""
    if p.empty:
        return p.assign(home_pts=np.nan, away_pts=np.nan)
    out = []
    for sport, g in p.groupby("sport"):
        try:
            res = G.results(sport)
        except Exception:
            res = pd.DataFrame(columns=["date", "home", "away", "home_pts", "away_pts"])
        res = res[res.date >= pd.Timestamp(SEASON_START[sport])]
        idx = {}
        for r in res.itertuples():                              # the same teams meet in the same building more than once a season
            idx.setdefault((r.home, r.away), []).append(r)
        hp, ap = [], []
        for r in g.itertuples():
            day = pd.to_datetime(r.start, utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
            near = [x for x in idx.get((r.home, r.away), []) if abs((x.date - day).days) <= 1]
            f = min(near, key=lambda x: abs((x.date - day).days)) if near else None
            ok = f is not None and r.locked
            hp.append(f.home_pts if ok else np.nan)
            ap.append(f.away_pts if ok else np.nan)
        out.append(g.assign(home_pts=hp, away_pts=ap))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- record keeping
def score(d: pd.DataFrame) -> dict:
    """How a set of graded projections did, and how Kalshi's line did on the same games.
    Needs mu, total, home_pts, away_pts, mkt_margin, mkt_total, mkt_p_home."""
    d = d.dropna(subset=["home_pts", "away_pts", "mu"])
    if d.empty:
        return dict(games=0)
    act, tot = d.home_pts - d.away_pts, d.home_pts + d.away_pts
    dec = d[act != 0]
    out = dict(games=int(len(d)), winners=int(((dec.mu > 0) == (act[dec.index] > 0)).sum()), decided=int(len(dec)),
               margin_err=float((d.mu - act).abs().mean()), total_err=float((d.total - tot).abs().mean()))
    m = d.dropna(subset=["mkt_margin"])
    if len(m):
        am = m.home_pts - m.away_pts
        out |= dict(mkt_games=int(len(m)), margin_err_same=float((m.mu - am).abs().mean()), mkt_margin_err=float((m.mkt_margin - am).abs().mean()),
                    gap=float((m.mu - m.mkt_margin).abs().mean()))
        side = m[((m.mu - m.mkt_margin).abs() >= 1.0) & (am != m.mkt_margin)]
        out |= dict(ats_n=int(len(side)), ats_w=int((((side.mu - side.mkt_margin) * (side.home_pts - side.away_pts - side.mkt_margin)) > 0).sum()))
    w = d.dropna(subset=["mkt_p_home"])
    w = w[(w.home_pts != w.away_pts)]
    if len(w):
        out |= dict(mkt_winners=int(((w.mkt_p_home > 0.5) == (w.home_pts > w.away_pts)).sum()), mkt_decided=int(len(w)),
                    winners_same=int(((w.mu > 0) == (w.home_pts > w.away_pts)).sum()))
    t = d.dropna(subset=["mkt_total"])
    if len(t):
        at = t.home_pts + t.away_pts
        out |= dict(total_err_same=float((t.total - at).abs().mean()), mkt_total_err=float((t.mkt_total - at).abs().mean()))
        ou = t[((t.total - t.mkt_total).abs() >= 1.0) & (at != t.mkt_total)]
        out |= dict(ou_n=int(len(ou)), ou_w=int((((ou.total - ou.mkt_total) * (ou.home_pts + ou.away_pts - ou.mkt_total)) > 0).sum()))
    return out


def backtest() -> pd.DataFrame:
    """This season's walk-forward projections (each made from ratings as they stood before that game) with Kalshi's
    pre-game line for the same game, from the settled-market table. One row per game."""
    from .models import stack
    t = stack.market_table()
    if "home" not in t.columns:
        return pd.DataFrame()
    rows = []
    for (sport, game), g in t.groupby(["sport", "game"]):
        r0 = g.iloc[0]
        if pd.Timestamp(r0.date) < pd.Timestamp(SEASON_START[sport]):
            continue
        y = g.assign(side="yes", mid=g.p_mkt, team_code=np.where(g.is_home == True, "H", np.where(g.is_home == False, "A", "")))       # noqa: E712
        m = market_line(y, "H")
        rows.append(dict(sport=sport, game=game, date=pd.Timestamp(r0.date), home=r0.home, away=r0.away, mu=float(r0.mu), total=float(r0.total_hat),
                         home_pts=float(r0.home_pts), away_pts=float(r0.away_pts), mkt_p_home=m["p_home"], mkt_margin=m["margin"], mkt_total=m["total"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- NFL team profiles (nflverse play-by-play)
UNITS = [  # key, label, what it is, higher is better for the offence
    ("pass_epa", "Passing efficiency", "EPA per dropback", True), ("rush_epa", "Rushing efficiency", "EPA per designed run", True),
    ("success", "Successful plays", "Success rate", True), ("explosive", "Explosive plays", "Passes of 20+ or runs of 10+ yards", True),
    ("sack", "Sacks", "Sacks per dropback: taken by the offence, made by the defence", False), ("third", "Third down", "Conversion rate", True), ("redzone", "Red zone", "Touchdowns per trip inside the 20", True),
]


def nfl_profiles(season: int = 2026, fresh: bool = False) -> dict:
    """{team: profile} from this season's regular-season play-by-play. Every number is a plain season average: nothing
    is adjusted for opponent, and none of it feeds the projected score."""
    from bot import nfl_scenarios as S
    f = S.EXT / f"play_by_play_{season}.parquet"
    if fresh and f.exists() and (pd.Timestamp.now().timestamp() - f.stat().st_mtime) > 20 * 3600:
        f.unlink()
    cols = ["game_id", "week", "season_type", "posteam", "defteam", "epa", "success", "pass", "rush", "qb_dropback", "sack", "yards_gained", "down",
            "third_down_converted", "third_down_failed", "yardline_100", "fixed_drive", "fixed_drive_result", "wp", "score_differential",
            "half_seconds_remaining", "game_seconds_remaining", "qb_kneel", "qb_spike", "play_type"]
    p = S._get("pbp", f"play_by_play_{season}")[cols]
    p = p[(p.season_type == "REG") & p.posteam.notna()]
    a = p[((p["pass"] == 1) | (p.rush == 1)) & p.epa.notna() & (p.qb_kneel != 1) & (p.qb_spike != 1)].copy()
    a["is_drop"], a["is_run"] = (a.qb_dropback == 1), (a.rush == 1) & (a.qb_dropback != 1)
    a["expl"] = ((a.is_drop & (a.yards_gained >= 20)) | (a.is_run & (a.yards_gained >= 10))).astype(float)
    a["neutral"] = a.down.isin([1, 2]) & (a.score_differential.abs() <= 7) & a.wp.between(0.2, 0.8) & (a.half_seconds_remaining > 120)

    def side(key: str) -> pd.DataFrame:
        g = a.groupby(key)
        d = pd.DataFrame({"epa": g.epa.mean(), "success": g.success.mean(), "explosive": g.expl.mean(), "plays": g.size(),
                          "pass_epa": a[a.is_drop].groupby(key).epa.mean(), "rush_epa": a[a.is_run].groupby(key).epa.mean(),
                          "sack": a[a.is_drop].groupby(key).sack.mean()})
        td = p.groupby(key)[["third_down_converted", "third_down_failed"]].sum()
        d["third"] = td.third_down_converted / (td.third_down_converted + td.third_down_failed)
        dr = p.dropna(subset=["fixed_drive"]).groupby(["game_id", key, "fixed_drive"]).agg(res=("fixed_drive_result", "first"), deep=("yardline_100", "min"))
        dr["pts"] = dr.res.map({"Touchdown": 7.0, "Field goal": 3.0}).fillna(0.0)
        dd = dr.groupby(level=key)
        d["ppd"] = dd.pts.mean()
        rz = dr[dr.deep <= 20]
        d["redzone"] = (rz.res == "Touchdown").groupby(level=key).mean()
        return d

    off, de = side("posteam"), side("defteam")
    n = a[a.neutral]
    pass_rate = n.groupby("posteam").is_drop.mean()
    # tempo: seconds between consecutive snaps of one drive in neutral situations (5-45 s, so stoppages and breaks do not count)
    s = p[p.play_type.isin(["pass", "run"])].sort_values(["game_id", "fixed_drive", "game_seconds_remaining"], ascending=[True, True, False])
    gap = s.groupby(["game_id", "fixed_drive"]).game_seconds_remaining.diff(-1)
    ok = s.down.isin([1, 2, 3]) & (s.score_differential.abs() <= 7) & s.wp.between(0.2, 0.8) & (s.half_seconds_remaining > 120) & gap.between(5, 45)
    tempo = gap[ok].groupby(s.posteam[ok]).mean()
    games = a.groupby("posteam").game_id.nunique()
    wk = a.groupby(["posteam", "week"]).epa.mean().rename("off").to_frame().join(
        a.groupby(["defteam", "week"]).epa.mean().rename("def").rename_axis(["posteam", "week"]), how="outer")
    opp = a.groupby(["posteam", "week"]).defteam.first()
    through = int(a.week.max())

    def rank(sr: pd.Series, high_good: bool) -> pd.Series:
        return sr.rank(ascending=not high_good, method="min").astype(int)

    out = {}
    net = off.epa - de.epa
    ranks = {"off": {k: rank(off[k], hg) for k, _, _, hg in UNITS}, "def": {k: rank(de[k], not hg) for k, _, _, hg in UNITS}}
    r_off, r_def, r_net = rank(off.epa, True), rank(de.epa, False), rank(net, True)
    for t in off.index:
        form = []
        for w in range(max(1, through - 5), through + 1):
            if (t, w) in wk.index and wk.loc[(t, w)].notna().all():
                form.append(dict(week=w, opp=str(opp.get((t, w), "")), net=float(wk.loc[(t, w), "off"] - wk.loc[(t, w), "def"])))
            else:
                form.append(dict(week=w, opp="", net=None))
        out[t] = dict(
            games=int(games[t]), through_week=through, net_epa=float(net[t]), net_rank=int(r_net[t]), off_epa=float(off.epa[t]), off_rank=int(r_off[t]),
            def_epa=float(de.epa[t]), def_rank=int(r_def[t]), ppd=float(off.ppd[t]), ppd_allowed=float(de.ppd[t]),
            pass_rate=float(pass_rate.get(t, np.nan)), tempo=float(tempo.get(t, np.nan)),
            off={k: dict(v=float(off[k][t]), rank=int(ranks["off"][k][t])) for k, _, _, _ in UNITS},
            deff={k: dict(v=float(de[k][t]), rank=int(ranks["def"][k][t])) for k, _, _, _ in UNITS}, form=form)
    lg = dict(pass_rate=float(n.is_drop.mean()), tempo=float(gap[ok].mean()), through_week=through, teams=len(out))
    return dict(teams=out, league=lg)


# ---------------------------------------------------------------- assembling the page's data
def _records(sport: str) -> tuple[dict, dict]:
    """({team: 'W-L'}, {team: last six results}) this season."""
    try:
        r = G.results(sport)
    except Exception:
        return {}, {}
    r = r[r.date >= pd.Timestamp(SEASON_START[sport])]
    rec, last = {}, {}
    for g in r.itertuples():
        for team, opp, pf, pa, at in ((g.home, g.away, g.home_pts, g.away_pts, "vs"), (g.away, g.home, g.away_pts, g.home_pts, "at")):
            w, l, t = rec.get(team, (0, 0, 0))
            rec[team] = (w + (pf > pa), l + (pf < pa), t + (pf == pa))
            last.setdefault(team, []).append(dict(date=g.date.strftime("%b %-d"), opp=f"{at} {opp}", pf=int(pf), pa=int(pa)))
    return ({t: f"{w}-{l}" + (f"-{x}" if x else "") for t, (w, l, x) in rec.items()}, {t: v[-6:] for t, v in last.items()})


def _notes(sport: str, home: str, away: str) -> list[str]:
    """Availability facts we can state: the official NFL report for the week, or tonight's NBA report."""
    out = []
    try:
        if sport == "NBA":
            from bot import nba_injuries as NI
            rep = NI.fetch(log=False)
            names = {NBA_NAMES.get(home): home, NBA_NAMES.get(away): away}
            for r in rep[rep.espn_team.isin(list(names)) & rep.tag.isin(["out", "doubtful", "questionable"])].itertuples():
                out.append(f"{names[r.espn_team]}: {r.player} {r.tag}" + (f" ({r.injury})" if r.injury else ""))
    except Exception:
        pass
    return out[:14]


def build(con=None) -> dict:
    """Everything the page shows, as one dictionary (also written to data/board/board.json)."""
    from .models import stack
    con = con or store.connect()
    p = grade(picks(con))
    rt = stack.live()
    now = pd.Timestamp.now(tz="UTC")
    try:
        prof = nfl_profiles(fresh=True)
    except Exception as ex:
        prof = dict(teams={}, league={}, error=str(ex)[:120])
    latest = {}
    try:
        from . import pipeline
        f = pipeline.OUT / "latest.json"
        latest = json.loads(f.read_text()) if f.exists() else {}
    except Exception:
        pass
    watch = {}
    for d in latest.get("decisions", []):
        if d.get("decision") == "WAIT":
            watch.setdefault(d.get("game_key"), []).append(f"{d['side'].upper()} {d['title']} at {d['ask'] * 100:.0f}c (ours {d['p_est']:.0%}; wait for {d.get('wait_price', 0) * 100:.0f}c)")
    games, sports = [], {}
    eff_by = {"NFL": nfl_reasons(), "NBA": nba_reasons()}
    saved_by = {}
    try:
        from .models import nba_eff, nfl_eff
        saved = json.loads(nfl_eff.SAVE.read_text()) if nfl_eff.SAVE.exists() else {}
        saved_by = {"NFL": saved, "NBA": json.loads(nba_eff.SAVE.read_text()) if nba_eff.SAVE.exists() else {}}
    except Exception:
        saved = {}
    bt = backtest()
    bt_scores = {s_: (score(bt[bt.sport == s_]) if len(bt) else {}) for s_ in ("NFL", "NBA", "NCAAF")}
    for sport in ("NFL", "NBA", "NCAAF"):
        rec, last = _records(sport)
        R = rt.get(sport)
        ranked = sorted(R.r.items(), key=lambda kv: -kv[1]) if R else []
        if sport == "NCAAF":                                    # rank only teams that have played this season
            ranked = [kv for kv in ranked if kv[0] in rec]
        rk = {t: i + 1 for i, (t, _) in enumerate(ranked)}
        sports[sport] = dict(teams=len(ranked), sigma=float(R.sig) if R else None, hfa=float(R.p["hfa"]) if R else None)
        g = p[p.sport == sport] if len(p) else p
        for r in g.itertuples():
            start = pd.to_datetime(r.start, utc=True)
            if (now - start).days > 16:
                continue
            final = r.home_pts == r.home_pts
            item = dict(id=r.game_key.replace(":", "-"), sport=sport, start=start.isoformat(), home=r.home, away=r.away,
                        home_name=name_of(sport, r.home), away_name=name_of(sport, r.away), rec_home=rec.get(r.home, ""), rec_away=rec.get(r.away, ""),
                        proj_home=round(r.proj_home, 1), proj_away=round(r.proj_away, 1), mu=round(r.mu, 2), total=round(r.total, 1), sigma=round(r.sigma, 1),
                        p_home=round(r.p_home, 3), mkt_p_home=_r(r.mkt_p_home, 3), mkt_margin=_r(r.mkt_margin, 1), mkt_total=_r(r.mkt_total, 1),
                        recorded=r.recorded_at, first_recorded=r.first_recorded, revisions=int(r.revisions), locked=bool(r.locked),
                        status=("final" if final else "live or awaiting result" if r.locked else "upcoming"),
                        home_pts=(int(r.home_pts) if final else None), away_pts=(int(r.away_pts) if final else None),
                        rating_home=_r(R.r.get(r.home), 1) if R else None, rating_away=_r(R.r.get(r.away), 1) if R else None,
                        rank_home=rk.get(r.home), rank_away=rk.get(r.away), form_home=last.get(r.home, []), form_away=last.get(r.away, []),
                        watch=watch.get(r.game_key, []), notes=(_notes(sport, r.home, r.away) if not r.locked else []),
                        model_version=r.model_version, why=why(sport, r, R, eff_by.get(sport, {}), saved_by.get(sport, {}), bt_scores.get(sport, {})))
            games.append(item)
    record = dict(live={s: score(p[p.sport == s]) for s in ("NFL", "NBA", "NCAAF")} if len(p) else {},
                  backtest={s: score(bt[bt.sport == s]) for s in ("NFL", "NBA", "NCAAF")} if len(bt) else {},
                  first_pick=(p.first_recorded.min() if len(p) else None))
    if len(bt):
        b = bt[bt.sport == "NFL"].copy()
        b["week"] = b.date.dt.to_period("W-TUE").astype(str)
        record["nfl_weeks"] = [dict(week=w, **score(x)) for w, x in b.groupby("week")][-8:]
    record["nfl_model"] = saved
    record["nba_model"] = saved_by.get("NBA", {})
    try:                                             # the latest replay of finished games through the pick logic (quantsport/replay.py)
        rp = json.loads((botcfg.DATA_DIR / "replay_latest.json").read_text())
        record["replay"] = dict(start=rp["start"], end=rp["end"], summary=rp["summary"],
                                games=[{k: g[k] for k in ("sport", "kick", "home", "away", "home_pts", "away_pts", "margin", "model_mu", "kalshi_mu", "pick", "pick_won", "pick_conf", "gap")}
                                       | dict(top=(g["parts"][0] if g["parts"] else None)) for g in rp["games"]])
    except Exception:
        pass
    out = dict(made=now.isoformat(timespec="minutes"), games=sorted(games, key=lambda x: x["start"]), sports=sports, profiles=prof,
               units=[dict(key=k, label=l, what=w, high_good=hg) for k, l, w, hg in UNITS], record=record,
               model_version=latest.get("model_version", ""))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "board.json").write_text(json.dumps(out, default=str))
    return out


def _r(v, n: int):
    return None if v is None or v != v else round(float(v), n)
