"""Replay a stretch of finished games through the pick logic, exactly as it would have run.

For every game in the window:
  model      the projection made from data before that game (NFL: the play-by-play model with its named parts;
             NBA and college football: the points-rating model), nothing from the game itself
  Kalshi     the line our own daily scan saw the last time it ran before kickoff (data/qs_scans/), so this is the
             price the system actually had in front of it, not a line looked up afterwards
  pick       the pick rule as it stands: follow Kalshi's line unless the model has earned a weight (it has not)
  result     the final score

Then the questions that matter: how did the picks do, how did the model do on its own, who was right when the two
disagreed, and what would it have cost to bet every pick at the price we saw.

`python -m quantsport replay --start 2026-11-25 --end 2026-11-30` writes data/replay_<start>_<end>.json.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from bot import config as botcfg

from . import board
from . import gamedata as G
from . import mathx as M

SCANS = botcfg.DATA_DIR / "qs_scans"


def kalshi_seen(start, end) -> dict:
    """{game_key: what the last scan before kickoff saw} for games starting in [start, end]."""
    fs = sorted(SCANS.glob("*.parquet"))
    if not fs:
        return {}
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    d = d[d.kind.isin(["winner", "spread", "total"])].copy()
    d["run_time"] = pd.to_datetime(d.run_id.str[:15], format="%Y%m%dT%H%M%S", utc=True)
    d["start"] = pd.to_datetime(d.start, utc=True)
    kick = d.groupby("game_key").start.min()                        # a game in progress can be re-listed with a later time: the first is the kickoff
    d["kick"] = d.game_key.map(kick)
    day = d.kick.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()        # the window is in US Eastern dates, as fans read a schedule
    d = d[(day >= pd.Timestamp(start)) & (day <= pd.Timestamp(end)) & (d.run_time < d.kick)]
    last = d.groupby("game_key").run_time.transform("max")
    d = d[d.run_time == last]
    seg = d.ticker.str.split("-").str[-1]
    d["team_code"] = seg.str.extract(r"^([A-Z]+)")[0].fillna("")
    num = pd.to_numeric(seg.str.extract(r"(\d+)$")[0], errors="coerce")
    d["line"] = np.where(d.kind.isin(["spread", "total"]), num - 0.5, np.nan)          # "wins by over 3.5" is ticker suffix 4
    d.loc[d.kind == "total", "team_code"] = ""
    out = {}
    for key, g in d.groupby("game_key"):
        codes = [c for c in g[(g.kind == "winner") & (g.side == "yes")].team_code.unique() if c]
        teams = key.split(":")[1][7:]
        if len(codes) != 2:
            continue
        away_c = codes[0] if teams.startswith(codes[0]) and not (teams.startswith(codes[1]) and len(codes[1]) > len(codes[0])) else codes[1]
        home_c = codes[1] if away_c == codes[0] else codes[0]
        m = board.market_line(g, home_c)
        w = g[(g.kind == "winner") & (g.side == "yes")].set_index("team_code")
        out[key] = dict(sport=g.sport.iloc[0], kick=g.kick.iloc[0], seen=g.run_time.iloc[0], home_code=home_c, away_code=away_c, **m,
                        ask_home=float(w.ask.get(home_c, np.nan)), ask_away=float(w.ask.get(away_c, np.nan)),
                        tickers={home_c: f"{w.ticker.get(home_c, '')}", away_c: f"{w.ticker.get(away_c, '')}"})
    return out


def _names(seen: dict, k=None) -> dict:
    """{game_key: (away, home)} in the results tables' own team names."""
    out, need = {}, {}
    for key, s in seen.items():
        if s["sport"] == "NFL":
            out[key] = (G.NFL_ALIAS.get(s["away_code"], s["away_code"]), G.NFL_ALIAS.get(s["home_code"], s["home_code"]))
        elif s["sport"] == "NBA":
            out[key] = (s["away_code"], s["home_code"])
        else:
            need[key] = s
    if need:                                                         # college teams: the market title carries the school's name
        from bot.kalshi import data_client
        k = k or data_client()
        tick = [t for s in need.values() for t in s["tickers"].values() if t]
        title = {}
        for i in range(0, len(tick), 100):
            try:
                for m in k.request("GET", "/markets", params={"tickers": ",".join(tick[i:i + 100]), "limit": 100}).get("markets") or []:
                    title[m["ticker"]] = re.sub(r"\s+wins.*$", "", m.get("title", ""))
            except Exception as e:
                print(f"  ! college team names: {str(e)[:80]}")
        res = G.results("NCAAF")
        res = res[res.date >= pd.Timestamp("2026-08-01")]
        opts = sorted(set(res.home) | set(res.away))
        for key, s in need.items():
            got = [G.match_name(title.get(s["tickers"].get(c, ""), ""), opts) for c in (s["away_code"], s["home_code"])]
            if all(n and sc >= 0.82 for n, sc in got):
                out[key] = (got[0][0], got[1][0])
    return out


def _models(sports) -> dict:
    """{sport: {(date, home, away): projection made before the game}}."""
    from .models import ratings as RT
    from .models import stack
    par = json.loads(stack.MODELS.read_text()).get("ratings", {}) if stack.MODELS.exists() else {}
    out = {}
    for sport in sports:
        res = G.results(sport)
        d, _ = RT.walk(sport, res, **par.get(sport, {}))
        if sport == "NBA":                                   # the efficiency + players model, where it has a projection
            try:
                from .models import nba_eff
                w = nba_eff.walk().dropna(subset=["mu"])
                w = w.assign(key=w.date.dt.strftime("%Y-%m-%d") + w.home + w.away).drop_duplicates("key").set_index("key")
                key = d.date.dt.strftime("%Y-%m-%d") + d.home + d.away
                d = d.assign(mu=key.map(w.mu).fillna(d.mu).values, total=key.map(w.total_hat).fillna(d.total).values, eff=key.isin(w.index).values)
            except Exception as e:
                print(f"  ! NBA model unavailable for the replay: {str(e)[:80]}")
        out[sport] = (d, res)
    return out


def run(start: str, end: str, k=None, verbose: bool = True) -> dict:
    from scipy.stats import norm

    from .models import nfl_eff
    seen = kalshi_seen(start, end)
    names = _names(seen, k)
    models = _models(sorted({s["sport"] for s in seen.values()}))
    saved = json.loads(nfl_eff.SAVE.read_text()) if nfl_eff.SAVE.exists() else {}
    w_nfl = nfl_eff.blend_weight(saved)
    # NFL: the play-by-play model, rebuilt as of each game day with coefficients from earlier games only
    nfl = {}
    if any(s["sport"] == "NFL" for s in seen.values()):
        data = nfl_eff.load()
        t, q, sched = data
        wd = nfl_eff.walk(nfl_eff.PARAMS, data)
        for g in sched[sched.home_score.notna() & (sched.date >= pd.Timestamp(start) - pd.Timedelta(days=1)) & (sched.date <= pd.Timestamp(end) + pd.Timedelta(days=1))].itertuples():
            past = wd[wd.date < g.date]
            coef = nfl_eff.fit_points(past)
            rt = nfl_eff.ratings(t, q, g.date)
            p = nfl_eff.predict(rt, coef, g.home_team, g.away_team, g.home_qb_id if isinstance(g.home_qb_id, str) else None,
                                g.away_qb_id if isinstance(g.away_qb_id, str) else None, 0.0, g.location == "Neutral")
            nfl[(g.home_team, g.away_team)] = p | dict(line_margin=g.spread_line, line_total=g.total_line)
    games = []
    for key, s in sorted(seen.items(), key=lambda kv: kv[1]["kick"]):
        if key not in names:
            continue
        away, home = names[key]
        d, res = models[s["sport"]]
        day = s["kick"].tz_convert("America/New_York").tz_localize(None).normalize()
        r = res[(res.home == home) & (res.away == away) & ((res.date - day).abs() <= pd.Timedelta(days=1))]
        if r.empty:
            continue
        r = r.iloc[-1]
        e = d[(d.home == home) & (d.away == away) & (d.date == r.date)]
        if e.empty:
            continue
        e = e.iloc[-1]
        mu, total, sigma, parts = float(e.mu), float(e.total), float(e.sigma), []
        model = "efficiency + players" if (s["sport"] == "NBA" and bool(getattr(e, "eff", False))) else "points rating"
        if s["sport"] == "NFL" and (home, away) in nfl:
            x = nfl[(home, away)]
            mu, total, sigma, parts, model = x["mu"], x["total"], x["sigma"], sorted(x["parts"], key=lambda p_: -abs(p_["pts"])), "play-by-play"
        act = float(r.home_pts - r.away_pts)
        has = s["margin"] is not None
        w = w_nfl if s["sport"] == "NFL" else 0.0
        pick_mu = (s["margin"] + w * (mu - s["margin"])) if has else mu
        p_home = s["p_home"] if s["p_home"] is not None else float(1 - norm.cdf(0, mu, sigma))
        # the winner follows Kalshi's winner price when there is one (a margin ladder can be missing or sit on the other side of zero)
        pick_home = (s["p_home"] > 0.5) if (s["p_home"] is not None and w == 0) else (pick_mu > 0)
        ask = s["ask_home"] if pick_home else s["ask_away"]
        cost = (ask + M.fee(ask)) if ask == ask and 0 < ask < 1 else None
        won = (act > 0) == pick_home if act != 0 else None
        games.append(dict(
            key=key, sport=s["sport"], kick=s["kick"].isoformat(), seen_hours_before=round((s["kick"] - s["seen"]).total_seconds() / 3600, 1),
            home=home, away=away, home_pts=int(r.home_pts), away_pts=int(r.away_pts), margin=act, total=float(r.home_pts + r.away_pts),
            model=model, model_mu=round(mu, 2), model_total=round(total, 1), kalshi_mu=(None if not has else round(s["margin"], 2)),
            kalshi_total=(None if s["total"] is None else round(s["total"], 1)), kalshi_p_home=s["p_home"],
            pick=(home if pick_home else away), pick_mu=round(pick_mu, 2), pick_conf=round(p_home if pick_home else 1 - p_home, 3), pick_won=won,
            model_won=(None if act == 0 else bool((mu > 0) == (act > 0))), gap=(None if not has else round(mu - s["margin"], 2)),
            bet_cost=cost, bet_pnl=(None if cost is None or won is None else (1.0 - cost if won else -cost)),
            parts=[dict(label=p_["label"], pts=round(p_["pts"], 2)) for p_ in parts][:6]))
    out = dict(start=start, end=end, made=pd.Timestamp.now(tz="UTC").isoformat(timespec="minutes"), games=games,
               summary={sp: summarise([g for g in games if g["sport"] == sp]) for sp in ("NFL", "NBA", "NCAAF")} | {"ALL": summarise(games)})
    (botcfg.DATA_DIR / f"replay_{start}_{end}.json").write_text(json.dumps(out, indent=1, default=str))
    (botcfg.DATA_DIR / "replay_latest.json").write_text(json.dumps(out, default=str))
    if verbose:
        print(report(out))
    return out


def summarise(gs: list[dict]) -> dict:
    """The scorecard for one group of replayed games."""
    if not gs:
        return dict(games=0)
    d = pd.DataFrame(gs)
    dec = d[d.margin != 0]
    out = dict(games=int(len(d)), pick_w=int(dec.pick_won.sum()), pick_n=int(len(dec)), model_w=int(dec.model_won.sum()),
               model_miss=float((d.model_mu - d.margin).abs().mean()), model_total_miss=float((d.model_total - d.total).abs().mean()),
               avg_conf=float(dec.pick_conf.mean()))
    k = d.dropna(subset=["kalshi_mu"])
    if len(k):
        out |= dict(kalshi_n=int(len(k)), kalshi_miss=float((k.kalshi_mu - k.margin).abs().mean()), model_miss_same=float((k.model_mu - k.margin).abs().mean()))
        for name, lo in (("gap15", 1.5), ("gap3", 3.0)):
            x = k[(k.gap.abs() >= lo) & (k.margin != k.kalshi_mu)]
            out[name + "_n"] = int(len(x))
            out[name + "_model"] = int(((x.gap * (x.margin - x.kalshi_mu)) > 0).sum())
        flip = k[(k.model_mu > 0) != (k.kalshi_mu > 0)]
        flip = flip[flip.margin != 0]
        out |= dict(diff_winner_n=int(len(flip)), diff_winner_model=int(flip.model_won.sum()))
    kt = d.dropna(subset=["kalshi_total"])
    if len(kt):
        out |= dict(kalshi_total_miss=float((kt.kalshi_total - kt.total).abs().mean()), model_total_miss_same=float((kt.model_total - kt.total).abs().mean()))
    qc = k[k.parts.map(lambda ps: any("quarterback change" in p_["label"] for p_ in ps))] if len(k) and "parts" in k else k.iloc[:0]
    if len(qc):
        out |= dict(qb_change_n=int(len(qc)), qb_change_model_miss=float((qc.model_mu - qc.margin).abs().mean()), qb_change_kalshi_miss=float((qc.kalshi_mu - qc.margin).abs().mean()))
    top = d[d.parts.map(len) > 0] if "parts" in d else d.iloc[:0]
    if len(top):                                                    # did the model's single biggest reason point at the side that covered Kalshi's number?
        t2 = top.dropna(subset=["kalshi_mu"])
        out |= dict(top_reason_n=int(len(top)), top_reason_right=int(sum((g_["parts"][0]["pts"] > 0) == (g_["margin"] > 0) for g_ in top.to_dict("records") if g_["margin"] != 0)))
    b = d.dropna(subset=["bet_pnl"])
    if len(b):
        se = float(b.bet_pnl.std(ddof=1) / np.sqrt(len(b))) if len(b) > 1 else float("nan")
        out |= dict(bets=int(len(b)), staked=float(b.bet_cost.sum()), pnl=float(b.bet_pnl.sum()), roi=float(b.bet_pnl.sum() / b.bet_cost.sum()),
                    roi_se=float(se * len(b) / b.bet_cost.sum()))
    return out


def report(o: dict) -> str:
    L = [f"\nREPLAY {o['start']} to {o['end']}: every finished game our scans saw before kickoff, run through the pick logic.",
         "model = projection from earlier games only; Kalshi = the line our last scan before kickoff saw; pick = follow Kalshi unless the model has earned a weight.\n"]
    names = {"NFL": "NFL", "NBA": "NBA", "NCAAF": "College football", "ALL": "All three"}
    for sp in ("NFL", "NBA", "NCAAF", "ALL"):
        s = o["summary"].get(sp) or {}
        if not s.get("games"):
            continue
        L.append(f"{names[sp]}: {s['games']} games")
        L.append(f"  picks        {s['pick_w']}/{s['pick_n']} winners ({s['pick_w'] / s['pick_n']:.0%}); the prices implied {s['avg_conf']:.0%}")
        L.append(f"  model alone  {s['model_w']}/{s['pick_n']} winners ({s['model_w'] / s['pick_n']:.0%})")
        if s.get("kalshi_n"):
            L.append(f"  margin miss  model {s['model_miss_same']:.1f} points, Kalshi {s['kalshi_miss']:.1f} ({s['kalshi_n']} games with a Kalshi margin)")
            if s.get("kalshi_total_miss") is not None:
                L.append(f"  total miss   model {s['model_total_miss_same']:.1f}, Kalshi {s['kalshi_total_miss']:.1f}")
            L.append(f"  disagreed by 1.5+ points: result on the model's side {s['gap15_model']}/{s['gap15_n']}; by 3+: {s['gap3_model']}/{s['gap3_n']}; "
                     f"named different winners: model right {s['diff_winner_model']}/{s['diff_winner_n']}")
        if s.get("top_reason_n"):
            L.append(f"  the model's biggest single reason pointed at the team that won in {s['top_reason_right']}/{s['top_reason_n']} games")
        if s.get("qb_change_n"):
            L.append(f"  games with a quarterback change ({s['qb_change_n']}): margin miss model {s['qb_change_model_miss']:.1f}, Kalshi {s['qb_change_kalshi_miss']:.1f}")
        if s.get("bets"):
            L.append(f"  betting $1 contracts on every pick at the ask we saw: staked ${s['staked']:.2f}, result {s['pnl']:+.2f} ({s['roi']:+.1%} +/- {s['roi_se']:.1%})")
        L.append("")
    nfl = [g for g in o["games"] if g["sport"] == "NFL"]
    if nfl:
        L.append("NFL game by game (margins from the home side; + = home):")
        L.append(f"  {'game':13s} {'model':>6s} {'Kalshi':>7s} {'actual':>7s}  {'pick':5s} {'':5s}  biggest reason in the model")
        for g in nfl:
            top = g["parts"][0] if g["parts"] else None
            L.append(f"  {g['away'] + ' at ' + g['home']:13s} {g['model_mu']:+6.1f} {('' if g['kalshi_mu'] is None else format(g['kalshi_mu'], '+.1f')):>7s} {g['margin']:+7.0f}  "
                     f"{g['pick']:5s} {('won' if g['pick_won'] else 'lost' if g['pick_won'] is not None else 'tie'):5s}  "
                     + (f"{top['label']} ({top['pts']:+.1f})" if top else ""))
    return "\n".join(L)
