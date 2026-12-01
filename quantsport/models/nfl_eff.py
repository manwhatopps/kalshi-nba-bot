"""NFL efficiency model: a projected score that can say why.

The points-rating model (`ratings.py`) knows only final scores, so the only reason it can give for a pick is "this team
has been outscoring people". This model is built from play-by-play so each projection splits into named parts:

  1. Unit ratings. For passing and for rushing, every offence and every defence gets a rating in EPA per play,
     adjusted for opponent: a ridge regression of each game's EPA per play on (offence, defence, home), with recent
     games weighted more (a half-life in days, so last season still counts a little) and thin samples pulled to average.
  2. Quarterback. Each quarterback has his own EPA per dropback, pulled toward a backup-level prior until he has
     played enough. A team's passing rating was earned by the quarterbacks who took its snaps; if this week's starter
     is someone else, the passing rating moves by the difference.
  3. The matchup. Expected EPA per play for an offence = its pass rate x (pass offence + opponent pass defence)
     + its run rate x (rush offence + opponent rush defence). Home and away each get one number.
  4. Points. Margin = home field + k x (home expected EPA/play - away expected EPA/play) + rest. Total likewise from
     the sum. k, home field and the rest effect are fitted only on games played before the one being projected.

Everything is walk-forward: a game is projected from ratings and coefficients that use earlier games only.
`evaluate()` scores it against the points-rating model and against the closing betting line on the same games, and
asks the question that matters: does it add anything once you know the line? `python -m quantsport nflmodel`.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from bot import config as botcfg

SEASONS = (2022, 2023, 2024, 2025, 2026)
# half_life, ridge and qb_beta were chosen on the 2023-24 seasons only (27 combinations); 2025-26 is the untouched check.
# The quarterback adjustment was the one setting that helped in both halves (about 0.1 point of margin miss).
# Rest days were tested and left out: a rest term made 2023-24 worse and 2025-26 slightly better, so it has not earned
# a place. Rest is still shown on each game as a fact.
# 2026-12-01, after the survey of public models (docs/MODEL_RESEARCH.md): a quarterback's rating now remembers about
# two and a half years (qb_half_life) with a heavier prior, and defences are pulled to average twice as hard as offences
# (defence carries over less from game to game). Both changes improved 2023-24 and 2025-26. Tested and rejected because
# they did not improve both: dropping garbage time, discounting turnovers, capping big plays, separate pass and rush
# weights, bye and division modifiers, ratings fitted to earlier closing lines, and adding the points model's margin.
PARAMS = dict(half_life=120.0, ridge=150.0, ridge_def=2.0, qb_half_life=900.0, qb_n0=500.0, qb_prior=-0.06, qb_beta=1.0, min_fit=150, use_rest=False)
SAVE = botcfg.DATA_DIR / "nfl_eff.json"
try:                                   # settings promoted by the tuning bench (quantsport/tune.py), if any
    PARAMS.update(json.loads((botcfg.DATA_DIR / "model_params.json").read_text()).get("nfl", {}))
except Exception:
    pass
VERSION = "nfl-eff-1"


# ---------------------------------------------------------------- data
def load(seasons=SEASONS, fresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(team-game rows, quarterback-game rows, schedule). One row per game and offence."""
    from bot import nfl_scenarios as S

    from .. import gamedata as G
    cols = ["game_id", "season", "posteam", "defteam", "home_team", "epa", "pass", "rush", "qb_dropback", "qb_kneel", "qb_spike", "id", "name"]
    parts = []
    for y in seasons:
        f = S.EXT / f"play_by_play_{y}.parquet"
        if fresh and y == max(seasons) and f.exists() and (pd.Timestamp.now().timestamp() - f.stat().st_mtime) > 20 * 3600:
            f.unlink()
        p = S._get("pbp", f"play_by_play_{y}")[cols]
        parts.append(p[p.posteam.notna() & p.epa.notna() & ((p["pass"] == 1) | (p.rush == 1)) & (p.qb_kneel != 1) & (p.qb_spike != 1)])
    p = pd.concat(parts, ignore_index=True)
    p["db"] = (p.qb_dropback == 1)
    sched = G._fetch(G.NFL_GAMES, "nfl/games_live.parquet", 6)
    sched = sched[sched.season.isin(seasons)].copy()
    sched["date"] = pd.to_datetime(sched.gameday)
    g = p.groupby(["game_id", "posteam", "defteam", "home_team"])
    t = pd.DataFrame({"db": g.db.sum(), "db_epa": p[p.db].groupby(["game_id", "posteam", "defteam", "home_team"]).epa.sum(),
                      "ru": (~p.db).groupby([p.game_id, p.posteam, p.defteam, p.home_team]).sum(),
                      "ru_epa": p[~p.db].groupby(["game_id", "posteam", "defteam", "home_team"]).epa.sum()}).fillna(0.0).reset_index()
    t = t.merge(sched[["game_id", "date", "season", "week", "location"]], on="game_id")
    t["home"] = np.where(t.location == "Neutral", 0.5, (t.posteam == t.home_team).astype(float))
    q = p[p.db].groupby(["game_id", "posteam", "id", "name"]).agg(n=("epa", "size"), epa=("epa", "sum")).reset_index()
    q = q.merge(sched[["game_id", "date"]], on="game_id")
    return t, q, sched


# ---------------------------------------------------------------- ratings as of a date
def _ridge(rows: pd.DataFrame, n_col: str, epa_col: str, teams: list[str], as_of, half_life: float, ridge: float, ridge_def: float = 1.0) -> dict:
    """Opponent-adjusted offence and defence ratings (EPA per play) for one play type, from games before `as_of`."""
    r = rows[(rows.date < as_of) & (rows[n_col] > 0)]
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    w = r[n_col].values * 0.5 ** ((as_of - r.date).dt.days.values / half_life)
    y = r[epa_col].values / r[n_col].values
    mu = float(np.average(y, weights=w)) if len(r) else 0.0
    X = np.zeros((len(r), 2 * n + 1))
    X[np.arange(len(r)), [idx[t] for t in r.posteam]] = 1.0
    X[np.arange(len(r)), [n + idx[t] for t in r.defteam]] = 1.0
    X[:, 2 * n] = r.home.values - 0.5
    # offences keep their rating, defences are pulled to average harder, the shared home effect is barely shrunk
    A = X.T @ (X * w[:, None]) + np.diag(np.r_[np.full(n, ridge), np.full(n, ridge * ridge_def), ridge * 0.1])
    b = np.linalg.solve(A, X.T @ (w * (y - mu))) if len(r) else np.zeros(2 * n + 1)
    return dict(mu=mu, off={t: float(b[idx[t]]) for t in teams}, deff={t: float(b[n + idx[t]]) for t in teams}, home=float(b[2 * n]))


def ratings(t: pd.DataFrame, q: pd.DataFrame, as_of, par: dict = PARAMS) -> dict:
    """Everything known before `as_of`: unit ratings, pass rates, quarterback values and who has been taking the snaps."""
    as_of = pd.Timestamp(as_of)
    teams = sorted(set(t.posteam) | set(t.defteam))
    P = _ridge(t, "db", "db_epa", teams, as_of, par["half_life"], par["ridge"], par.get("ridge_def", 1.0))
    R = _ridge(t, "ru", "ru_epa", teams, as_of, par["half_life"], par["ridge"], par.get("ridge_def", 1.0))
    r = t[t.date < as_of]
    w = 0.5 ** ((as_of - r.date).dt.days / par["half_life"])
    lg = float((r.db * w).sum() / ((r.db + r.ru) * w).sum()) if len(r) else 0.58
    num, den = (r.db * w).groupby(r.posteam).sum(), ((r.db + r.ru) * w).groupby(r.posteam).sum()
    pass_rate = {tm: float((num.get(tm, 0) + 60 * lg) / (den.get(tm, 0) + 60)) for tm in teams}
    qq = q[q.date < as_of]
    # a quarterback's own rating has a long memory; the team's mix uses the team's shorter one, because the question
    # is "this starter against whoever earned the team's passing rating"
    wl = 0.5 ** ((as_of - qq.date).dt.days / par.get("qb_half_life", par["half_life"]))
    qn, qe = (qq.n * wl).groupby(qq.id).sum(), (qq.epa * wl).groupby(qq.id).sum()
    lgq = float(qe.sum() / qn.sum()) if qn.sum() > 0 else 0.0
    qb = {k: float((qe[k] - lgq * qn[k] + par["qb_n0"] * par["qb_prior"]) / (qn[k] + par["qb_n0"])) for k in qn.index}
    wq = 0.5 ** ((as_of - qq.date).dt.days / par["half_life"])
    share = (qq.n * wq).groupby([qq.posteam, qq.id]).sum()
    team_q, usual = {}, {}
    for tm in teams:
        if tm in share.index.get_level_values(0):
            s = share[tm]
            team_q[tm] = float((s * pd.Series({k: qb[k] for k in s.index})).sum() / s.sum())
            usual[tm] = str(s.idxmax())
    names = qq.sort_values("date").groupby("id").name.last().to_dict()
    return dict(as_of=str(as_of.date()), teams=teams, P=P, R=R, pass_rate=pass_rate, lg_pass=lg, qb=qb, team_q=team_q, usual=usual, qb_names=names,
                qb_n={k: float(v) for k, v in qn.items()})


def features(rt: dict, home: str, away: str, qb_home: str | None = None, qb_away: str | None = None, neutral: bool = False, par: dict = PARAMS) -> dict:
    """Expected EPA per play for each offence in this matchup, split into the parts a reader would name."""
    P, R = rt["P"], rt["R"]
    out = {}
    for side, off, de, qb_id, h in (("home", home, away, qb_home, 0.0 if neutral else 0.5), ("away", away, home, qb_away, 0.0 if neutral else -0.5)):
        pr = rt["pass_rate"].get(off, rt["lg_pass"])
        dq = 0.0
        if qb_id and off in rt["team_q"]:
            q = rt["qb"].get(qb_id, par["qb_prior"])                     # a quarterback never seen before is treated as a backup
            dq = par["qb_beta"] * (q - rt["team_q"][off])
        out[side] = dict(pass_rate=pr, pass_off=P["off"].get(off, 0.0), pass_def=P["deff"].get(de, 0.0), rush_off=R["off"].get(off, 0.0),
                         rush_def=R["deff"].get(de, 0.0), qb=dq, field=pr * P["home"] * h * 2 * 0.5 + (1 - pr) * R["home"] * h * 2 * 0.5,
                         base=pr * P["mu"] + (1 - pr) * R["mu"])
        o = out[side]
        o["e"] = o["base"] + pr * (o["pass_off"] + o["pass_def"] + o["qb"]) + (1 - pr) * (o["rush_off"] + o["rush_def"]) + o["field"]
    return out


# ---------------------------------------------------------------- walk-forward
def walk(par: dict = PARAMS, data=None, verbose: bool = False) -> pd.DataFrame:
    """Every finished game from the second season on, projected from what was known before it."""
    t, q, sched = data or load()
    done = sched[sched.home_score.notna() & (sched.season > min(sched.season))].sort_values("date")
    rows, cache = [], {}
    for g in done.itertuples():
        if g.date not in cache:
            cache = {g.date: ratings(t, q, g.date, par)}                # all games of a day share one set of ratings
        rt = cache[g.date]
        f = features(rt, g.home_team, g.away_team, g.home_qb_id if isinstance(g.home_qb_id, str) else None,
                     g.away_qb_id if isinstance(g.away_qb_id, str) else None, g.location == "Neutral", par)
        rows.append(dict(game_id=g.game_id, season=int(g.season), week=int(g.week), date=g.date, home=g.home_team, away=g.away_team,
                         x=f["home"]["e"] - f["away"]["e"], s=f["home"]["e"] + f["away"]["e"],
                         rest=(float(np.clip((g.home_rest or 7) - (g.away_rest or 7), -7, 7)) if par.get("use_rest") else 0.0),
                         neutral=float(g.location == "Neutral"), margin=float(g.home_score - g.away_score), total=float(g.home_score + g.away_score),
                         spread_line=g.spread_line, total_line=g.total_line))
    d = pd.DataFrame(rows)
    mu, tot, sig, sigt, coef = [], [], [], [], []
    for i, g in enumerate(d.itertuples()):                              # coefficients from earlier games only
        past = d.iloc[:i]
        past = past[past.date < g.date]
        if len(past) < par["min_fit"]:
            mu.append(np.nan); tot.append(np.nan); sig.append(np.nan); sigt.append(np.nan); coef.append(None)
            continue
        c = fit_points(past)
        mu.append(c["hfa"] * (1 - g.neutral) + c["k"] * g.x + c["rest"] * g.rest)
        tot.append(c["t0"] + c["kt"] * g.s)
        sig.append(c["sigma"]); sigt.append(c["sigma_t"]); coef.append(c)
    d["mu"], d["total_hat"], d["sigma"], d["sigma_t"] = mu, tot, sig, sigt
    d.attrs["coef"] = coef[-1] if coef else None
    return d


def fit_points(past: pd.DataFrame) -> dict:
    """Points from expected EPA per play: margin = hfa x (not neutral) + k x difference + rest x rest days; total = t0 + kt x sum."""
    X = np.column_stack([1 - past.neutral.values, past.x.values, past.rest.values])
    b, *_ = np.linalg.lstsq(X, past.margin.values, rcond=None)
    res = past.margin.values - X @ b
    Xt = np.column_stack([np.ones(len(past)), past.s.values])
    bt, *_ = np.linalg.lstsq(Xt, past.total.values, rcond=None)
    rt_ = past.total.values - Xt @ bt
    return dict(hfa=float(b[0]), k=float(b[1]), rest=float(b[2]), t0=float(bt[0]), kt=float(bt[1]), sigma=float(res.std(ddof=3)), sigma_t=float(rt_.std(ddof=2)),
                n=int(len(past)))


# ---------------------------------------------------------------- one upcoming game, with its reasons
def predict(rt: dict, coef: dict, home: str, away: str, qb_home: str | None, qb_away: str | None, rest: float = 0.0, neutral: bool = False,
            par: dict = PARAMS) -> dict:
    """Projected margin, total and the named parts of the margin in points (home side positive)."""
    from scipy.stats import norm
    f = features(rt, home, away, qb_home, qb_away, neutral, par)
    k, h, a = coef["k"], f["home"], f["away"]
    same = {"home": bool(qb_home) and qb_home == rt["usual"].get(home), "away": bool(qb_away) and qb_away == rt["usual"].get(away)}
    parts = [   # with the usual starter, his small difference from the team's quarterback mix stays inside the passing line
        (f"{home} passing against {away} pass defence", k * h["pass_rate"] * (h["pass_off"] + h["pass_def"] + (h["qb"] if same["home"] else 0.0))),
        (f"{home} rushing against {away} run defence", k * (1 - h["pass_rate"]) * (h["rush_off"] + h["rush_def"])),
        (f"{away} passing against {home} pass defence", -k * a["pass_rate"] * (a["pass_off"] + a["pass_def"] + (a["qb"] if same["away"] else 0.0))),
        (f"{away} rushing against {home} run defence", -k * (1 - a["pass_rate"]) * (a["rush_off"] + a["rush_def"])),
        ("Home field", (0.0 if neutral else coef["hfa"]) + k * (h["field"] - a["field"])),
        ("Rest", coef["rest"] * rest),
        ("Play mix", k * (h["base"] - a["base"])),
    ]
    for side, tm, qb_id, sgn in (("home", home, qb_home, 1), ("away", away, qb_away, -1)):
        o = f[side]
        if abs(o["qb"]) > 1e-9 and not same[side]:
            usual = rt["qb_names"].get(rt["usual"].get(tm, ""), "the usual starter")
            who = rt["qb_names"].get(qb_id, "a backup-level quarterback")
            parts.append((f"{tm} quarterback change: {who} starting, where the passing rating was earned mostly by {usual}", sgn * k * o["pass_rate"] * o["qb"]))
    mu = sum(v for _, v in parts)
    total = coef["t0"] + coef["kt"] * (h["e"] + a["e"])
    return dict(home=home, away=away, mu=float(mu), total=float(total), sigma=coef["sigma"], sigma_t=coef["sigma_t"],
                p_home=float(1 - norm.cdf(0, mu, coef["sigma"])), proj_home=float((total + mu) / 2), proj_away=float((total - mu) / 2),
                parts=[dict(label=l, pts=float(v)) for l, v in parts if abs(v) >= 0.05],
                qb_home=rt["qb_names"].get(qb_home or "", None), qb_away=rt["qb_names"].get(qb_away or "", None),
                units=dict(home={k_: round(v, 4) for k_, v in h.items()}, away={k_: round(v, 4) for k_, v in a.items()}))


def upcoming(data=None, par: dict = PARAMS) -> dict:
    """{(home, away): prediction} for scheduled games not yet played, from ratings as of now. The schedule's projected
    starter is used for the quarterback; a starter listed Out or Doubtful on the injury report is replaced by a backup-level
    quarterback, and the prediction says so."""
    t, q, sched = data or load(fresh=True)
    d = walk(par, (t, q, sched))
    coef = d.attrs["coef"] or fit_points(d)
    now = pd.Timestamp.now().normalize()
    rt = ratings(t, q, now + pd.Timedelta(days=1), par)
    out_qb = set()
    try:
        from bot import nfl_form
        inj = nfl_form.injuries(fresh=True)
        cur = inj[inj.season == inj.season.max()]
        cur = cur[cur.week == cur.week.max()]
        out_qb = set(cur[cur.report_status.isin(["Out", "Doubtful"])].gsis_id)
    except Exception:
        pass
    res = {}
    for g in sched[sched.home_score.isna() & (sched.date >= now) & (sched.date <= now + pd.Timedelta(days=9))].itertuples():
        qh = g.home_qb_id if isinstance(g.home_qb_id, str) else rt["usual"].get(g.home_team)
        qa = g.away_qb_id if isinstance(g.away_qb_id, str) else rt["usual"].get(g.away_team)
        flags = []
        for side, tm, qid in (("home", g.home_team, qh), ("away", g.away_team, qa)):
            if qid in out_qb:
                # who took the snaps in the team's last game, if it was someone else who is not also out; otherwise a backup-level unknown
                lastg = q[q.posteam == tm]
                lastg = lastg[lastg.date == lastg.date.max()].sort_values("n", ascending=False)
                sub = next((i for i in lastg.id if i != qid and i not in out_qb), "backup") if len(lastg) else "backup"
                flags.append(f"{rt['qb_names'].get(qid, 'the starter')} ({tm}) is listed out or doubtful: projected with "
                             + (rt["qb_names"].get(sub, "a backup-level quarterback") if sub != "backup" else "a backup-level quarterback"))
                if side == "home":
                    qh = sub
                else:
                    qa = sub
        rest = float(np.clip((g.home_rest or 7) - (g.away_rest or 7), -7, 7)) if par.get("use_rest") else 0.0
        p = predict(rt, coef, g.home_team, g.away_team, qh, qa, rest, g.location == "Neutral", par)
        p |= dict(flags=flags, line_margin=(float(g.spread_line) if g.spread_line == g.spread_line else None),
                  line_total=(float(g.total_line) if g.total_line == g.total_line else None), week=int(g.week), rest_days=(int(g.home_rest or 7), int(g.away_rest or 7)))
        res[(g.home_team, g.away_team)] = p
    return dict(games=res, coef=coef, as_of=rt["as_of"], rt=rt)


GAPS = [(1.5, 3.0), (3.0, 5.0), (5.0, 99.0)]


def gap_record(d: pd.DataFrame) -> list[dict]:
    """When the model and the closing line disagreed by this many points, how often did the result land on the model's
    side of the line? Under 50% means the line was the better guide, and the bigger the gap the more that matters."""
    m = d.dropna(subset=["mu", "spread_line"])
    m = m[m.margin != m.spread_line]
    gap = m.mu - m.spread_line
    out = []
    for lo, hi in GAPS:
        x = m[(gap.abs() >= lo) & (gap.abs() < hi)]
        w = int((((x.mu - x.spread_line) * (x.margin - x.spread_line)) > 0).sum())
        out.append(dict(lo=lo, hi=hi, n=int(len(x)), model_side=w, share=(w / len(x) if len(x) else None)))
    return out


def blend_weight(saved: dict | None = None) -> float:
    """How far a pick may move from the line toward the model. Zero unless the model earned a weight over two standard
    errors once the line is known (the same rule the fund uses for every model)."""
    saved = saved if saved is not None else (json.loads(SAVE.read_text()) if SAVE.exists() else {})
    a = saved.get("add_to_line") or {}
    return float(np.clip(a.get("coef", 0.0), 0.0, 1.0)) if a.get("z", 0.0) > 2 else 0.0


# ---------------------------------------------------------------- does it work?
def evaluate(d: pd.DataFrame | None = None, verbose: bool = True) -> dict:
    """Walk-forward accuracy against the points-rating model and the closing line, and whether it adds to the line."""
    import statsmodels.api as sm

    from .. import gamedata as G
    from . import ratings as RT
    from . import stack
    d = d if d is not None else walk()
    d = d.dropna(subset=["mu"]).copy()
    g = G.results("NFL")
    elo, _ = RT.walk("NFL", g, **{k: v for k, v in (json.loads(stack.MODELS.read_text()).get("ratings", {}).get("NFL", {}) if stack.MODELS.exists() else {}).items()})
    elo["key"] = elo.date.dt.strftime("%Y-%m-%d") + elo.home + elo.away
    d["key"] = d.date.dt.strftime("%Y-%m-%d") + d.home + d.away
    d = d.merge(elo[["key", "mu", "total"]].rename(columns={"mu": "elo_mu", "total": "elo_total"}), on="key", how="left")
    rows = []
    for label, x in [("all", d)] + [(str(s), v) for s, v in d.groupby("season")]:
        m = x.dropna(subset=["spread_line", "elo_mu"])
        dec = m[m.margin != 0]
        row = dict(games=len(m), eff_winners=float(((dec.mu > 0) == (dec.margin > 0)).mean()), elo_winners=float(((dec.elo_mu > 0) == (dec.margin > 0)).mean()),
                   line_winners=float(((dec.spread_line > 0) == (dec.margin > 0))[dec.spread_line != 0].mean()),
                   eff_miss=float((m.mu - m.margin).abs().mean()), elo_miss=float((m.elo_mu - m.margin).abs().mean()), line_miss=float((m.spread_line - m.margin).abs().mean()),
                   eff_total_miss=float((m.total_hat - m.total).abs().mean()), elo_total_miss=float((m.elo_total - m.total).abs().mean()),
                   line_total_miss=float((m.total_line - m.total).abs().mean()))
        side = m[((m.mu - m.spread_line).abs() >= 1.5) & (m.margin != m.spread_line)]
        row["ats"] = float((((side.mu - side.spread_line) * (side.margin - side.spread_line)) > 0).mean()) if len(side) else float("nan")
        row["ats_n"] = len(side)
        rows.append(dict(season=label) | row)
    tab = pd.DataFrame(rows)
    m = d.dropna(subset=["spread_line", "elo_mu"])
    fit = sm.OLS(m.margin, sm.add_constant(m[["spread_line", "mu"]])).fit(cov_type="HC1")
    fit2 = sm.OLS(m.margin, sm.add_constant(m[["spread_line", "elo_mu"]])).fit(cov_type="HC1")
    out = dict(table=tab, add_to_line=dict(coef=float(fit.params["mu"]), z=float(fit.tvalues["mu"]), line=float(fit.params["spread_line"]), n=int(len(m))),
               elo_add_to_line=dict(coef=float(fit2.params["elo_mu"]), z=float(fit2.tvalues["elo_mu"])), coef=d.attrs.get("coef"))
    out["gaps"] = gap_record(d)
    SAVE.write_text(json.dumps(dict(version=VERSION, made=pd.Timestamp.now(tz="UTC").isoformat(timespec="minutes"), params=PARAMS,
                                    table=json.loads(tab.to_json(orient="records")), add_to_line=out["add_to_line"], elo_add_to_line=out["elo_add_to_line"],
                                    gaps=out["gaps"]), indent=1))
    if verbose:
        pd.set_option("display.width", 240)
        show = tab.copy()
        for c in ("eff_winners", "elo_winners", "line_winners", "ats"):
            show[c] = show[c].map(lambda v: f"{v:.1%}")
        print(f"\nNFL EFFICIENCY MODEL ({VERSION}), walk-forward: every game projected from play-by-play before it. 'line' is the closing betting line.")
        print("winners = share of games the favourite it named won; miss = average points off on the margin / total; ats = record against the line when it differs by 1.5+.\n")
        print(show.round(2).to_string(index=False))
        a = out["add_to_line"]
        print(f"\nDoes it add to the line? margin ~ line + model on {a['n']} games: the line's weight is {a['line']:.2f}, the model's {a['coef']:+.2f} (z {a['z']:+.1f}). "
              f"For the points-rating model the weight is {out['elo_add_to_line']['coef']:+.2f} (z {out['elo_add_to_line']['z']:+.1f}).")
        print("A weight near zero means: once you know the line, the model tells you nothing more about the margin.")
        print("\nWhen the model and the line disagreed, how often did the result fall on the model's side of the line?")
        for g_ in out["gaps"]:
            if g_["n"]:
                print(f"  gap {g_['lo']:g}-{g_['hi']:g} points: {g_['model_side']}/{g_['n']} = {g_['share']:.1%}" if g_["hi"] < 90 else f"  gap {g_['lo']:g}+ points: {g_['model_side']}/{g_['n']} = {g_['share']:.1%}")
    return out
