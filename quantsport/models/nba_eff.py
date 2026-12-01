"""NBA model: team efficiency, the players actually available, and results, combined; each projection says why.

Built after a survey of public NBA models (docs/MODEL_RESEARCH.md). The one idea every strong public model shares is
that a team is the players who are in uniform tonight, weighted by the minutes they usually play. So:

  1. Team efficiency. Opponent-adjusted offence and defence in points per 100 possessions (possessions estimated from
     the box score), and pace, by ridge regression with recent games weighted more.
  2. Players available. Every player has a box-score value per minute (Game Score against the league average, pulled
     to average until he has played enough). Tonight's strength is the sum over the players available of value x usual
     minutes, with the minutes scaled to a full game. Usual minutes are used, never the minutes he ended up playing.
  3. Results. The points-rating model's margin (`ratings.py`), which sees only final scores.
  4. Points. margin = a + b1 x efficiency + b2 x results + b3 x (home strength - away strength), fitted only on
     earlier games. Total likewise from efficiency x pace and the results model's total.

Settings were chosen on 2025-26 and checked on 2026-27. Back-to-backs, rest difference, plus-minus per minute, a
"share of the usual rotation present" term and BPM-style weights were all tested; none improved both seasons.

Availability is the official NBA injury report as it stood at 5pm Eastern on game day (every hourly edition for
three seasons is open data: `quantsport/sdv.py`), so the walk-forward test knows only what was public before the game.
A listed player counts for his measured chance of playing: out 0%, doubtful 1%, questionable 46%, probable 88%,
"available" 78% (our own count over three seasons). The report is worth about 0.1-0.15 points of margin miss; knowing
who actually played instead of the 5pm report is no better. Tonight's games use ESPN's live report with the same rates.
`python -m quantsport nbamodel` runs the walk-forward test against the points model and Kalshi's line.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from bot import config as botcfg

PARAMS = dict(half_life=80.0, ridge=6.0, p_half=400.0, n0=200.0, usual_half=30.0, min_fit=300, refit=30)
# chance of playing by 5pm status, measured on 30,738 listings over three seasons (sdv.play_rates); re-measured by evaluate()
PLAY = {"out": 0.001, "doubtful": 0.011, "questionable": 0.463, "probable": 0.883, "available": 0.777, "day-to-day": 0.463}
SAVE = botcfg.DATA_DIR / "nba_eff.json"
try:                                   # settings promoted by the tuning bench (quantsport/tune.py), if any
    PARAMS.update(json.loads((botcfg.DATA_DIR / "model_params.json").read_text()).get("nba", {}))
except Exception:
    pass
VERSION = "nba-eff-1"
NEW_PLAYER = (12.0, -0.05)            # minutes and value per minute for someone with no history


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(player-game rows, team-game rows, games) from the box-score logs on file."""
    from bot.data import load_logs
    L = load_logs(topup=False).copy()
    L["game_date"] = pd.to_datetime(L.game_date)
    L["team"], L["opponent"] = L.team.replace({"SAN": "SAS"}), L.opponent.replace({"SAN": "SAS"})
    L = L[L.minutes > 0]
    L["gs"] = L.pts + 0.4 * L.fgm - 0.7 * L.fga - 0.4 * (L.fta - L.ftm) + 0.7 * L.oreb + 0.3 * L.dreb + L.stl + 0.7 * L.ast + 0.7 * L.blk - 0.4 * L.pf - L.tov
    tg = L.groupby(["game_id", "game_date", "season", "team", "opponent", "home"], as_index=False).agg(
        pts=("pts", "sum"), fga=("fga", "sum"), fta=("fta", "sum"), oreb=("oreb", "sum"), tov=("tov", "sum"))
    tg["poss_own"] = tg.fga + 0.44 * tg.fta - tg.oreb + tg.tov
    o = tg[["game_id", "team", "pts", "poss_own"]].rename(columns={"team": "opponent", "pts": "opp_pts", "poss_own": "poss_opp"})
    tg = tg.merge(o, on=["game_id", "opponent"])
    tg["poss"] = (tg.poss_own + tg.poss_opp) / 2
    tg["ortg"] = 100 * tg.pts / tg.poss
    h = tg[tg.home == 1]
    g = h[["game_id", "game_date", "season", "team", "opponent", "pts", "opp_pts"]].rename(columns={"team": "home", "opponent": "away", "pts": "home_pts", "opp_pts": "away_pts"})
    g["margin"], g["total"] = g.home_pts - g.away_pts, g.home_pts + g.away_pts
    return L, tg, g.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def team_ratings(tg: pd.DataFrame, day: int, teams: list[str], par: dict = PARAMS) -> dict | None:
    """Opponent-adjusted offence and defence (points per 100 possessions) and pace from games before `day`."""
    r = tg[tg.dv < day]
    if len(r) < 40:
        return None
    n, k = len(teams), np.arange(len(r))
    w = 0.5 ** ((day - r.dv.values) / par["half_life"])
    X = np.zeros((len(r), 2 * n + 1))
    X[k, r.oi.values] = 1
    X[k, n + r.di.values] = 1
    X[:, 2 * n] = r.home.values - 0.5
    mu = float(np.average(r.ortg.values, weights=w))
    b = np.linalg.solve(X.T @ (X * w[:, None]) + np.diag(np.r_[np.full(2 * n, par["ridge"]), par["ridge"] * 0.05]), X.T @ (w * (r.ortg.values - mu)))
    Xp = np.zeros((len(r), n))
    Xp[k, r.oi.values] = 1
    Xp[k, r.di.values] += 1
    mp = float(np.average(r.poss.values, weights=w))
    bp = np.linalg.solve(Xp.T @ (Xp * w[:, None]) + par["ridge"] * np.eye(n), Xp.T @ (w * (r.poss.values - mp)))
    return dict(mu=mu, off=b[:n], de=b[n:2 * n], home=float(b[2 * n]), pace_mu=mp, pace=bp)


class State:
    """Everything known so far about players and rosters, updated one day of games at a time."""

    def __init__(self, par: dict = PARAMS):
        self.par, self.P, self.usual, self.last = par, {}, {}, {}

    def league(self) -> float:
        m = sum(v[0] for v in self.P.values())
        return sum(v[1] for v in self.P.values()) / m if m > 0 else 0.0

    def value(self, pid, lg: float) -> float:
        v = self.P.get(pid)
        return NEW_PLAYER[1] if v is None or v[2] < 0.5 else (v[1] - lg * v[0]) / (v[0] + self.par["n0"])

    def minutes(self, pid) -> float:
        v = self.P.get(pid)
        return NEW_PLAYER[0] if v is None or v[2] < 0.5 else v[0] / v[2]

    def strength(self, players: list, lg: float, play: dict | None = None) -> float:
        """Sum of value x usual minutes over these players, minutes scaled to 240. `play` = chance each one plays."""
        if not players:
            return 0.0
        em = np.array([self.minutes(p) * (1.0 if play is None else play.get(p, 1.0)) for p in players])
        if em.sum() <= 0:
            return 0.0
        em = em * 240.0 / em.sum()
        return float(sum(e * self.value(p, lg) for e, p in zip(em, players)))

    def roster(self, team: str, day: int, days: int = 25) -> list:
        """Players who have appeared for this team recently (a long absence drops a player on its own)."""
        return [p for p, (m, d0) in self.usual.get(team, {}).items() if day - d0 <= days and m > 20]

    def update(self, day: int, team: str, pids, mins, gs) -> None:
        u = self.usual.setdefault(team, {})
        for p in list(u):
            m, d0 = u[p]
            if p not in set(pids):
                continue
        for p, mn, g_ in zip(pids, mins, gs):
            m, d0 = u.get(p, (0.0, day))
            u[p] = (m * 0.5 ** ((day - d0) / self.par["usual_half"]) + mn, day)
            v = self.P.get(p)
            if v is None:
                self.P[p] = [mn, g_, 1.0, day]
            else:
                dec = 0.5 ** ((day - v[3]) / self.par["p_half"])
                self.P[p] = [v[0] * dec + mn, v[1] * dec + g_, v[2] * dec + 1.0, day]
        self.last[team] = day


def _elo() -> tuple[pd.DataFrame, object]:
    from .. import gamedata as G
    from . import ratings as RT
    from . import stack
    par = json.loads(stack.MODELS.read_text()).get("ratings", {}).get("NBA", {}) if stack.MODELS.exists() else {}
    d, rt = RT.walk("NBA", G.results("NBA"), **par)
    d["key"] = d.date.dt.strftime("%Y-%m-%d") + d.home + d.away
    return d.drop_duplicates("key").set_index("key")[["mu", "total"]].rename(columns={"mu": "elo_mu", "total": "elo_total"}), rt


def walk(par: dict = PARAMS, data=None) -> pd.DataFrame:
    """Every game projected from what was known before it. attrs carry the final state for projecting upcoming games."""
    L, tg, g = data or load()
    teams = sorted(set(tg.team))
    ix = {t: i for i, t in enumerate(teams)}
    tg = tg.assign(dv=tg.game_date.values.astype("datetime64[D]").astype(int), oi=tg.team.map(ix), di=tg.opponent.map(ix))
    by_game = {k: v for k, v in L.groupby("game_id")}
    status, covered = {}, set()
    try:                                                   # the official report as it stood at 5pm on each game day
        from .. import sdv
        rep_ = sdv.injury_reports()
        days_ = rep_.gd.values.astype("datetime64[D]").astype(int)
        status = {(int(d_), int(p_)): str(s_).lower() for d_, p_, s_ in zip(days_, rep_.pid.values, rep_.status.values)}
        covered = set(int(d_) for d_ in days_)
    except Exception as e:
        print(f"  ! official injury reports unavailable, using who actually played: {str(e)[:80]}")
    st, out, rt = State(par), [], None
    for day, gd in g.groupby(g.game_date.values.astype("datetime64[D]").astype(int), sort=True):
        rt = team_ratings(tg, day, teams, par)
        lg = st.league()
        for r in gd.itertuples():
            pl = by_game[r.game_id]
            f = {}
            for side, tm in (("h", r.home), ("a", r.away)):
                ros = st.roster(tm, day)
                if day in covered and ros:                  # roster x chance of playing, from the report before the game
                    f["box_" + side] = st.strength(ros, lg, {p: PLAY.get(status.get((day, int(p)), ""), 1.0) for p in ros})
                else:                                       # no report on file for that day (or a team's first game): who played
                    f["box_" + side] = st.strength(list(pl[pl.team == tm].player_id.values), lg)
            f |= matchup(rt, ix, r.home, r.away) if rt is not None else dict(eff=np.nan, eff_total=np.nan)
            out.append(dict(game_id=r.game_id, date=r.game_date, season=r.season, home=r.home, away=r.away, margin=float(r.margin), total=float(r.total), **f))
        for r in gd.itertuples():
            pl = by_game[r.game_id]
            for tm in (r.home, r.away):
                x = pl[pl.team == tm]
                st.update(day, tm, x.player_id.values, x.minutes.values, x.gs.values)
    d = pd.DataFrame(out)
    d["box"] = d.box_h - d.box_a
    E, elo_rt = _elo()
    d["key"] = d.date.dt.strftime("%Y-%m-%d") + d.home + d.away
    d = d.join(E, on="key")
    d["mu"], cm = _wf(d, ["eff", "elo_mu", "box"], "margin", par)
    d["total_hat"], ct = _wf(d, ["eff_total", "elo_total"], "total", par)
    ok = d.mu.notna()
    names = L.sort_values("game_date").groupby("player_id").player_name.last().to_dict()
    d.attrs.update(state=st, teams=teams, ix=ix, tg=tg, coef=dict(margin=[float(v) for v in cm], total=[float(v) for v in ct],
                   sigma=float((d.mu[ok] - d.margin[ok]).std()), sigma_t=float((d.total_hat[ok] - d.total[ok]).std())), names=names, elo=elo_rt,
                   last_day=int(g.game_date.max().to_datetime64().astype("datetime64[D]").astype(int)))
    return d


def matchup(rt: dict, ix: dict, home: str, away: str) -> dict:
    hi, ai = ix[home], ix[away]
    pace = rt["pace_mu"] + rt["pace"][hi] + rt["pace"][ai]
    eh = rt["mu"] + rt["off"][hi] + rt["de"][ai] + rt["home"] * 0.5
    ea = rt["mu"] + rt["off"][ai] + rt["de"][hi] - rt["home"] * 0.5
    return dict(eff=(eh - ea) * pace / 100, eff_total=(eh + ea) * pace / 100, pace=pace, home_off=(rt["off"][hi] + rt["de"][ai]) * pace / 100,
                away_off=(rt["off"][ai] + rt["de"][hi]) * pace / 100, court=rt["home"] * pace / 100)


def _wf(d: pd.DataFrame, cols: list[str], target: str, par: dict) -> tuple[np.ndarray, np.ndarray]:
    """Walk-forward least squares: each game is projected with coefficients fitted on earlier games only."""
    X = np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])
    y, ok, dates = d[target].values, ~np.isnan(X).any(axis=1), d.date.values
    pred, b = np.full(len(d), np.nan), None
    for i in range(len(d)):
        if i < par["min_fit"] or not ok[i]:
            continue
        if b is None or i % par["refit"] == 0:
            m = (dates[:i] < dates[i]) & ok[:i]
            b, *_ = np.linalg.lstsq(X[:i][m], y[:i][m], rcond=None)
        pred[i] = X[i] @ b
    m = ok
    b_all, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
    return pred, b_all


def upcoming(games: list[tuple[str, str]], data=None, par: dict = PARAMS, report: pd.DataFrame | None = None) -> dict:
    """{'HOME|AWAY': projection with named parts} for games not yet played, using tonight's injury report."""
    from scipy.stats import norm

    from bot.data import norm_name
    d = walk(par, data)
    st, ix, coef, names = d.attrs["state"], d.attrs["ix"], d.attrs["coef"], d.attrs["names"]
    day = int(np.datetime64(pd.Timestamp.now().normalize(), "D").astype(int)) + 1
    rt = team_ratings(d.attrs["tg"], day, d.attrs["teams"], par)
    lg = st.league()
    if report is None:
        try:
            from bot import nba_injuries as NI
            report = NI.fetch(log=False)
        except Exception:
            report = pd.DataFrame(columns=["key", "tag", "injury"])
    status = dict(zip(report.key, report.tag)) if len(report) else {}       # ESPN's live tags: out / doubtful / questionable / probable / day-to-day
    a, b_eff, b_elo, b_box = coef["margin"]
    out = {}
    for home, away in games:
        if home not in ix or away not in ix or rt is None:
            continue
        m = matchup(rt, ix, home, away)
        E = d.attrs["elo"].predict(home, away)
        parts, notes, box = [], [], {}
        for side, tm, sgn in (("home", home, 1.0), ("away", away, -1.0)):
            ros = st.roster(tm, day)
            play = {p: PLAY.get(status.get(norm_name(names.get(p, "")), ""), 1.0) for p in ros}
            full, tonight = st.strength(ros, lg), st.strength(ros, lg, play)
            box[side] = tonight
            parts.append((f"{tm} roster at full strength", sgn * b_box * full))
            missing = sorted(((st.minutes(p), names.get(p, "?"), status.get(norm_name(names.get(p, "")), "")) for p in ros if play[p] < 1.0), reverse=True)
            if missing and abs(tonight - full) > 1e-9:
                who = ", ".join(f"{n} ({t})" for mn, n, t in missing[:4] if mn >= 10)
                parts.append((f"{tm} injuries: {who}" if who else f"{tm} injuries (bench players)", sgn * b_box * (tonight - full)))
                notes += [f"{tm}: {n} {t}, usually {mn:.0f} minutes" for mn, n, t in missing[:5] if mn >= 10]
        parts += [(f"{home} offence against {away} defence", b_eff * m["home_off"]), (f"{away} offence against {home} defence", -b_eff * m["away_off"]),
                  ("Home court", a + b_eff * m["court"]), ("Results so far (points rating)", b_elo * E.mu)]
        mu = sum(v for _, v in parts)
        t0, t_eff, t_elo = coef["total"]
        total = t0 + t_eff * m["eff_total"] + t_elo * E.total
        out[f"{home}|{away}"] = dict(home=home, away=away, mu=float(mu), total=float(total), sigma=coef["sigma"], sigma_t=coef["sigma_t"],
                                     p_home=float(1 - norm.cdf(0, mu, coef["sigma"])), proj_home=float((total + mu) / 2), proj_away=float((total - mu) / 2),
                                     parts=[dict(label=l, pts=float(v)) for l, v in parts if abs(v) >= 0.05], flags=notes, version=VERSION,
                                     log_through=str(pd.Timestamp(d.date.max()).date()))
    return out


def evaluate(d: pd.DataFrame | None = None, verbose: bool = True) -> dict:
    """Walk-forward accuracy against the points model and Kalshi's pre-game line, and whether it adds to that line."""
    import statsmodels.api as sm

    from .. import board
    from . import nfl_eff, stack
    d = d if d is not None else walk()
    d = d.dropna(subset=["mu"]).copy()
    t = stack.market_table()
    rows = []
    for (_, game), x in t[t.sport == "NBA"].groupby(["sport", "game"]):
        r0 = x.iloc[0]
        y = x.assign(side="yes", mid=x.p_mkt, team_code=np.where(x.is_home == True, "H", np.where(x.is_home == False, "A", "")))      # noqa: E712
        m = board.market_line(y, "H")
        rows.append(dict(key=pd.Timestamp(r0.date).strftime("%Y-%m-%d") + r0.home + r0.away, k_margin=m["margin"], k_total=m["total"]))
    d = d.join(pd.DataFrame(rows).drop_duplicates("key").set_index("key"), on="key")
    tab = []
    for label, x in [("all", d)] + [(str(s), v) for s, v in d.groupby("season")]:
        k = x.dropna(subset=["k_margin"])
        row = dict(season=label, games=len(x), eff_winners=float(((x.mu > 0) == (x.margin > 0)).mean()), elo_winners=float(((x.elo_mu > 0) == (x.margin > 0)).mean()),
                   eff_miss=float((x.mu - x.margin).abs().mean()), elo_miss=float((x.elo_mu - x.margin).abs().mean()),
                   eff_total_miss=float((x.total_hat - x.total).abs().mean()), elo_total_miss=float((x.elo_total - x.total).abs().mean()), line_games=len(k))
        if len(k):
            side = k[((k.mu - k.k_margin).abs() >= 1.5) & (k.margin != k.k_margin)]
            kt = k.dropna(subset=["k_total"])
            row |= dict(line_winners=float(((k.k_margin > 0) == (k.margin > 0)).mean()), line_miss=float((k.k_margin - k.margin).abs().mean()),
                        eff_miss_line_games=float((k.mu - k.margin).abs().mean()), ats=float((((side.mu - side.k_margin) * (side.margin - side.k_margin)) > 0).mean()),
                        ats_n=len(side), line_total_miss=float((kt.k_total - kt.total).abs().mean()) if len(kt) else None,
                        eff_total_miss_line_games=float((kt.total_hat - kt.total).abs().mean()) if len(kt) else None)
        tab.append(row)
    tab = pd.DataFrame(tab)
    k = d.dropna(subset=["k_margin"])
    fit = sm.OLS(k.margin, sm.add_constant(k[["k_margin", "mu"]])).fit(cov_type="HC1")
    gaps = nfl_eff.gap_record(k.rename(columns={"k_margin": "spread_line"}))
    out = dict(table=tab, add_to_line=dict(coef=float(fit.params["mu"]), z=float(fit.tvalues["mu"]), line=float(fit.params["k_margin"]), n=int(len(k))), gaps=gaps,
               coef=d.attrs.get("coef"))
    SAVE.write_text(json.dumps(dict(version=VERSION, made=pd.Timestamp.now(tz="UTC").isoformat(timespec="minutes"), params=PARAMS,
                                    table=json.loads(tab.to_json(orient="records")), add_to_line=out["add_to_line"], gaps=gaps), indent=1))
    if verbose:
        pd.set_option("display.width", 250)
        print(f"\nNBA MODEL ({VERSION}), walk-forward: team efficiency + players available + results. 'line' is Kalshi's pre-game line where we have it.")
        print("winners = share of games its favourite won; miss = average points off; ats = result on the model's side of Kalshi's number when 1.5+ apart.\n")
        show = tab.copy()
        for c in ("eff_winners", "elo_winners", "line_winners", "ats"):
            if c in show:
                show[c] = show[c].map(lambda v: "" if v != v or v is None else f"{v:.1%}")
        print(show.round(2).to_string(index=False))
        a = out["add_to_line"]
        print(f"\nDoes it add to Kalshi's line? margin ~ line + model on {a['n']} games: the line's weight is {a['line']:.2f}, the model's {a['coef']:+.2f} (z {a['z']:+.1f}).")
        for g_ in gaps:
            if g_["n"]:
                print(f"  model and Kalshi {g_['lo']:g}{'-' + format(g_['hi'], 'g') if g_['hi'] < 90 else '+'} points apart: result on the model's side {g_['model_side']}/{g_['n']} = {g_['share']:.1%}")
    return out
