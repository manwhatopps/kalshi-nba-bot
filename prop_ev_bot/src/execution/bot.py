"""The scan and the trading loop.

scan  : read-only, no API key. Lists Kalshi's NBA / NFL player prop markets, prices each with the model, weights the
        model by what it has earned against Kalshi's price, reads the order books and runs the fee-aware EV engine.
trade : the same scan, then orders. Demo exchange unless every production switch is on. PAPER_MODE writes the orders it
        would send to a file and sends nothing.

Order life cycle: proposed -> sent -> filled | resting -> cancelled (stale) ; every step is written to the ledger file.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import pickle
import time
import uuid
from dataclasses import asdict
from decimal import Decimal

import numpy as np
import pandas as pd

from .. import config
from ..data import kalshi_history as kh
from ..data.common import ROOT, norm_name, split_game_code, team_code
from ..features.pipeline import add_upcoming, build_features, feature_columns
from ..kalshi.auth import signer_from_settings
from ..kalshi.client import KalshiClient, KalshiError, SafetyError
from ..kalshi.mve_rfq import ComboTrader
from ..models import prop_model as M
from ..models.blend import MarketBlend
from ..models.correlation import CorrelationModel, Leg
from ..strategy import combo_builder as CB
from ..strategy import ev_engine as E
from .notifier import Notifier

DATA = ROOT / "data"
ORDER_PREFIX = "pev-"
BLOCK = {"out": "NO BET: listed out", "doubtful": "NO BET: listed doubtful", "questionable": "WAIT: listed questionable"}


# ------------------------------------------------------------------------------------------------ data for a slate
def load_logs(sport: str) -> pd.DataFrame:
    if sport == "nba":
        from ..data import nba_loader
        return kh.attach_lines(nba_loader.load_logs(), kh.game_lines("nba"))
    from ..data import nfl_loader
    return nfl_loader.load_logs()


def load_injuries(sport: str) -> pd.DataFrame:
    if sport == "nba":
        from ..data import nba_loader
        return nba_loader.injury_report()
    from ..data import nfl_loader
    return nfl_loader.injury_report()


async def live_lines(client: KalshiClient, sport: str, games: set[str]) -> pd.DataFrame:
    """Kalshi's own spread and total for today's games, read off its ladders (the same method as the history)."""
    rows = []
    for kind in ("SPREAD", "TOTAL"):
        try:
            ms = await client.markets(series_ticker=f"KX{sport.upper()}{kind}")
        except KalshiError:
            continue
        for m in ms:
            g = split_game_code(sport, m.game_code)
            if m.game_code not in games or g is None or m.floor_strike is None or not m.yes_bid or not m.yes_ask or m.yes_ask >= 1:
                continue
            code = m.ticker.split("-")[-1].rstrip("0123456789.")
            rows.append(dict(game=m.game_code, away=g[1], home=g[2], kind=kind.lower(), team=team_code(sport, code),
                             strike=float(m.floor_strike), price=float((m.yes_bid + m.yes_ask) / 2)))
    if not rows:
        return pd.DataFrame(columns=["game", "home_spread", "total"])
    return kh.lines_from_quotes(pd.DataFrame(rows))


def build_slate(sport: str, games: dict[str, tuple], lines: pd.DataFrame, logs: pd.DataFrame) -> pd.DataFrame:
    """Two rows per game (one per team) in the shape `add_upcoming` wants."""
    L = lines.set_index("game") if len(lines) else pd.DataFrame()
    week = {}
    if sport == "nfl":
        from ..data import nfl_loader
        try:
            sch = nfl_loader.schedule()
            for r in sch.itertuples():
                week[(r.game_date, r.home_team)] = (r.week, r.spread_line, r.total_line)
        except Exception:
            pass
    rows = []
    for code, (day, away, home) in games.items():
        sp = float(L.home_spread.get(code, np.nan)) if len(L) else np.nan
        tot = float(L.total.get(code, np.nan)) if len(L) else np.nan
        wk = np.nan
        if (day, home) in week:
            wk, s2, t2 = week[(day, home)]
            sp, tot = (s2 if sp != sp else sp), (t2 if tot != tot else tot)
        for team, opp, is_home, s in ((home, away, 1, sp), (away, home, 0, -sp)):
            rows.append(dict(game_id=code, game_date=day, team=team, opponent=opp, home=is_home, spread=s, total=tot, week=wk))
    return pd.DataFrame(rows)


def get_models(sport: str, X: pd.DataFrame, cols: list[str], params: dict | None = None, cache: bool = True) -> dict[str, M.PropModel]:
    """Fit on everything played so far. Cached per day and data size, so a second scan the same day is quick."""
    T = M.trainable(X, sport)
    f = DATA / "models" / f"{sport}_{T.game_date.max():%Y%m%d}_{len(T)}.pkl"
    if cache and f.exists():
        try:
            return pickle.loads(f.read_bytes())
        except Exception:
            pass
    models = M.fit_all(T, cols, sport, params=params)
    if cache:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(pickle.dumps(models))
    return models


# ------------------------------------------------------------------------------------------------ scan
async def scan(sport: str, settings, *, client: KalshiClient | None = None, logs: pd.DataFrame | None = None, injuries: pd.DataFrame | None = None,
               models: dict | None = None, blend: MarketBlend | None = None, days_ahead: int = 2, books: int = 40, today: dt.date | None = None,
               state: E.RiskState | None = None, params: dict | None = None, cache_models: bool = True, verbose: bool = True) -> dict:
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    own = client is None
    client = client or KalshiClient(settings)
    lim = E.Limits.from_settings(settings)
    today = today or dt.datetime.now(dt.timezone(dt.timedelta(hours=-5))).date()
    try:
        series = await client.prop_series(sport)
        say(f"{sport.upper()}: {len(series)} player prop series on Kalshi ({sum(s.protected for s in series)} protected)")
        mk, info, skipped = [], {}, []
        for s in series:
            stat, prot = kh.series_stat(sport, s.ticker)
            if stat is None:
                continue
            info[s.ticker] = s
            try:
                listed = await client.markets(series_ticker=s.ticker)
            except KalshiError as e:                                         # one series failing must not lose the whole scan
                skipped.append(f"{s.ticker} ({e.code})")
                continue
            for m in listed:
                g = split_game_code(sport, m.game_code)
                if g is None or not (0 <= (g[0].date() - today).days <= days_ahead) or m.status not in ("active", "open"):
                    continue
                mk.append((m, stat, prot, g))
        games = {m.game_code: g for m, _, _, g in mk}
        say(f"open markets in the next {days_ahead} days: {len(mk)} across {len(games)} games")
        out = dict(sport=sport, env=settings.env, at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), series=len(series),
                   markets=len(mk), games=len(games), priced=0, two_sided=0, opportunities=[], rejected=[], combos=[], notes=[])
        if skipped:
            out["notes"].append("could not list: " + ", ".join(skipped) + ". Kalshi limits listing calls without a key; wait a minute and scan again.")
        if not mk:
            out["notes"].append("no open player prop markets for upcoming games right now")
            return out

        logs = load_logs(sport) if logs is None else logs
        injuries = load_injuries(sport) if injuries is None else injuries
        if injuries.empty:
            out["notes"].append("injury report unavailable: availability is unknown, not assumed healthy")
        lines = await live_lines(client, sport, set(games)) if sport == "nba" else pd.DataFrame()
        slate = build_slate(sport, games, lines, logs)
        avail = None
        if len(injuries):
            days = pd.DataFrame({"game_date": sorted({g[0] for g in games.values()})})
            avail = injuries[["name_key", "status"]].merge(days, how="cross")
        X = build_features(add_upcoming(logs, slate), sport, avail)
        cols = feature_columns(X, sport)
        models = models or get_models(sport, X, cols, params, cache_models)
        blend = blend if blend is not None else MarketBlend.from_json(ROOT / "reports" / f"blend_{sport}.json")
        if not blend.earned():
            out["notes"].append("the model has not earned any weight against Kalshi's price in the walk-forward test, so its "
                                "probability is the market's and nothing can clear the fee. Run --mode backtest to re-measure.")
        up = X[X.minutes.isna() & (X.games_played >= 5)].drop_duplicates(["name_key", "game_date"], keep="last").set_index(["name_key", "game_date"])
        status = dict(zip(injuries.name_key, injuries.status)) if len(injuries) else {}

        rows = []
        for m, stat, prot, g in mk:
            name = m.title.split(":")[0].strip()
            key = (norm_name(name), g[0])
            if stat not in models or key not in up.index or m.floor_strike is None and stat != "td":
                continue
            line = float(np.ceil(float(m.floor_strike))) if m.floor_strike is not None else 1.0
            rows.append(dict(m=m, stat=stat, protected=prot, player=name, name_key=key[0], game=m.game_code, line=line, row=up.loc[key]))
        out["priced"] = len(rows)
        say(f"markets with a model row for the player: {len(rows)}")
        if not rows:
            return out
        R = pd.DataFrame([{k: v for k, v in r.items() if k not in ("m", "row")} for r in rows])
        F = pd.DataFrame([r["row"] for r in rows]).reset_index(drop=True)
        R["p_model"], R["gap"] = np.nan, 0.0
        for stat, idx in R.groupby("stat").groups.items():
            mod = models[stat]
            p = mod.prob_ge(F.loc[idx], R.loc[idx, "line"].to_numpy(float))
            R.loc[idx, "p_model"] = p
            R.loc[idx, "gap"] = M.protected_gap(p, mod.exit_rate, mod.exit_hit_ratio)
        bid = np.array([float(r["m"].yes_bid or 0) for r in rows])
        ask = np.array([float(r["m"].yes_ask or 1) for r in rows])
        R["yes_bid"], R["yes_ask"] = bid, ask
        two = (bid > 0) & (ask < 1) & (ask > bid) & (ask - bid <= lim.max_spread + 1e-9)     # only a tight market has a price
        R["p_mkt"] = np.where(two, (bid + ask) / 2, np.nan)
        out["two_sided"] = int(two.sum())
        # A protected contract refunds the pre-game price when the player leaves early short of the line. Its market
        # price already includes that, so the model's standard-rules probability is first put on the same footing
        # (worth-equivalent probability = p + gap x price) and only then compared with that market's own price.
        R["p_like"] = np.where(R.protected & two, R.p_model + R.gap * R.p_mkt.fillna(0), R.p_model)
        R["p_final"] = R.p_mkt
        R.loc[two, "p_final"] = blend.apply(R.stat[two].to_numpy(), R.p_like[two].to_numpy(), R.p_mkt[two].to_numpy())
        R["w_used"] = R.stat.map(lambda s: blend.weight(s).used)
        R["status"] = [status.get(k, "") for k in R.name_key]
        R["team"] = [r["row"].team for r in rows]
        R["player_id"] = [r["row"].player_id for r in rows]
        R["position"] = [r["row"].position for r in rows]

        # order books for the markets where the bot's probability is furthest from the price, plus the busiest ones
        R["gap_to_mkt"] = (R.p_final - R.p_mkt).abs()
        R["volume"] = [float(r["m"].volume or 0) for r in rows]
        pick = list(dict.fromkeys(list(R[two].sort_values("gap_to_mkt", ascending=False).index[:books]) + list(R[two].sort_values("volume", ascending=False).index[:books // 2])))
        obs = await client.orderbooks([rows[i]["m"].ticker for i in pick]) if pick else {}
        state = state or E.RiskState(lim.bankroll)
        legs = []
        for i in pick:
            r, m = R.loc[i], rows[i]["m"]
            ob = obs.get(m.ticker)
            if ob is None:
                continue
            s = info[m.series_ticker]
            bb, ba = ob.best_bid("yes"), ob.best_ask("yes")                  # the listing is a minute old: re-price from the book itself
            if bb is None or ba is None or ba <= bb or float(ba - bb) > lim.max_spread + 1e-9:
                continue
            R.loc[i, ["yes_bid", "yes_ask", "p_mkt"]] = float(bb), float(ba), float(bb + ba) / 2
            like = float(r.p_model + r.gap * R.loc[i, "p_mkt"]) if r.protected else float(r.p_model)
            R.loc[i, "p_like"] = like
            R.loc[i, "p_final"] = float(blend.apply([r.stat], [like], [R.loc[i, "p_mkt"]])[0])
            r = R.loc[i]
            opp = E.evaluate(m.ticker, float(r.p_final), ob, fee_type=s.fee_type, multiplier=s.fee_multiplier, lim=lim, state=state, game=r.game,
                             player=str(r.player_id), protected=bool(r.protected), protected_gap=0.0)
            o = opp[0]
            rec = dict(ticker=m.ticker, event_ticker=m.event_ticker, player=r.player, stat=r.stat, line=r.line, market="PROTECTED" if r.protected else "standard",
                       fee_type=s.fee_type, fee_multiplier=str(s.fee_multiplier), yes_bid=r.yes_bid, yes_ask=r.yes_ask, p_market=round(float(r.p_mkt), 4),
                       p_model=round(float(r.p_like), 4), p_used=round(float(r.p_final), 4), model_weight=round(float(r.w_used), 4), side=o.side,
                       route=o.route, price=str(o.price), contracts=o.contracts, fee=str(o.fee), break_even=round(o.break_even, 4),
                       net_ev_pct=round(o.net_ev_pct, 2), stake=round(o.stake, 2), spread=o.spread, depth_usd=round(o.depth_usd, 2),
                       injury=r.status, reasons=list(o.reasons), game=r.game)
            if r.status in BLOCK:
                o.ok, rec["reasons"] = False, [BLOCK[r.status]] + rec["reasons"]
            if o.ok:
                state.add(r.game, str(r.player_id), o.stake)
                out["opportunities"].append(rec)
            else:
                out["rejected"].append(rec)
            ya = ob.best_ask("yes")
            if ya is not None and r.status not in BLOCK:
                legs.append(Leg(r.game, r.team, str(r.player_id), r.stat, "yes", r.position, float(r.p_final), ticker=m.ticker,
                                event_ticker=m.event_ticker, price=float(ya), label=f"{r.player} {int(r.line)}+ {r.stat}"))
        out["rejected"].sort(key=lambda x: -x["net_ev_pct"])

        if len(legs) >= 2:                                                   # combos: what would be worth asking a quote on
            cm = CorrelationModel(sport).fit(X[X.minutes.notna()])
            for c in CB.build(legs, cm, lim, sizes=(2, 3), top=5, pool=16, min_lift=1.05):
                out["combos"].append(dict(legs=[dict(market_ticker=l.ticker, event_ticker=l.event_ticker, side=l.side, label=l.label) for l in c.legs],
                                          joint_p=round(c.joint_p, 4), if_independent=round(c.indep_p, 4), lift=round(c.lift, 3),
                                          legs_cost_product=round(c.reference_price, 4) if c.reference_price else None,
                                          max_fair_price=str(c.max_fair_price), contracts=c.contracts, notes=c.notes))
        out["client"] = dict(client.stats)
        return out
    finally:
        if own:
            await client.aclose()


def render_scan(r: dict, top: int = 12) -> str:
    L = [f"\n=== {r['sport'].upper()} scan on Kalshi {r['env'].upper()} at {r['at']} (read-only) ===",
         f"series {r['series']}   open markets {r['markets']}   games {r['games']}   priced by the model {r['priced']}   "
         f"with a usable price (tight two-sided market) {r['two_sided']}"]
    for n in r["notes"]:
        L.append("note: " + n)
    fmt = lambda o: (f"  {o['player'][:22]:22} {int(o['line']):>3}+ {o['stat']:8} {o['market'][:4]:4} bid/ask {o['yes_bid']:.2f}/{o['yes_ask']:.2f}  "
                     f"mkt {o['p_market']:.3f} model {o['p_model']:.3f} used {o['p_used']:.3f}  {o['side'].upper():3} {o['route']:5} @{o['price']} "
                     f"net EV {o['net_ev_pct']:+6.1f}%")
    if r["opportunities"]:
        L.append(f"+EV after fees ({len(r['opportunities'])}):")
        L += [fmt(o) + f"  x{o['contracts']} (${o['stake']:.2f})" for o in r["opportunities"][:top]]
    else:
        L.append("+EV after fees: none. NO BET on this slate.")
    if r["rejected"]:
        L.append(f"closest misses ({min(top, len(r['rejected']))} of {len(r['rejected'])} order books read):")
        L += [fmt(o) + "  | " + (o["reasons"][0] if o["reasons"] else "") for o in r["rejected"][:top]]
    if r["combos"]:
        L.append("combos, for information (joint probability uses box-score correlations that have not been tested against settled")
        L.append("combo prices; a quote would be accepted only at or below the walk-away price):")
        for c in r["combos"]:
            L.append(f"  {' + '.join(l['label'] for l in c['legs'])}: joint {c['joint_p']:.3f} (independent {c['if_independent']:.3f}, lift {c['lift']:.2f}), "
                     f"legs multiply to {c['legs_cost_product']}, walk away above ${c['max_fair_price']}")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ trade
def _ledger(env: str, rec: dict) -> None:
    DATA.mkdir(exist_ok=True)
    with open(DATA / f"orders_{env}.jsonl", "a") as f:
        f.write(json.dumps(dict(rec, at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")), default=str) + "\n")


async def cancel_stale(client: KalshiClient, max_age_s: float, now: float | None = None) -> list[str]:
    """Cancel this bot's resting orders older than `max_age_s`. Orders placed by anything else are left alone."""
    now = now or time.time()
    gone = []
    for o in await client.resting_orders():
        if not str(o.get("client_order_id", "")).startswith(ORDER_PREFIX):
            continue
        try:
            age = now - dt.datetime.fromisoformat(str(o.get("created_time")).replace("Z", "+00:00")).timestamp()
        except ValueError:
            age = max_age_s + 1
        if age > max_age_s:
            await client.cancel_order(o["order_id"])
            gone.append(o["order_id"])
    return gone


async def trade(sport: str, settings, *, cli_env: str = "demo", confirm_live: bool = False, cycles: int = 1, interval_s: float = 60.0,
                client: KalshiClient | None = None, notifier: Notifier | None = None, combos: bool = False, sleep=asyncio.sleep,
                verbose: bool = True, **scan_kw) -> dict:
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    live_ok, why = config.live_orders_allowed(settings, cli_env, confirm_live)
    if cli_env == "prod" and not live_ok:
        say(f"REFUSED: production orders are off ({why}). Nothing was sent.")
        return dict(status="refused", reason=why, orders=[])
    signer = signer_from_settings(settings) if client is None else client.signer
    if signer is None and not settings.paper_mode:
        say("No API key: set KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH in .env (see README). Nothing was sent.")
        return dict(status="no_key", orders=[])
    own = client is None
    client = client or KalshiClient(settings, signer, allow_live_orders=live_ok)
    notifier = notifier or Notifier(settings)
    mode = "PAPER (no orders sent)" if settings.paper_mode else f"{settings.env.upper()} orders"
    say(f"trade mode: {mode}")
    lim = E.Limits.from_settings(settings)
    result = dict(status="ok", mode=mode, orders=[], cancelled=[], combos=[], cycles=0)
    try:
        state = E.RiskState(lim.bankroll)
        start_equity = None
        for cycle in range(cycles):
            if not settings.paper_mode:                                      # reconcile with the exchange before deciding anything
                bal = float(await client.balance())
                pos = await client.positions()
                at_risk = sum(abs(float(p.get("market_exposure_dollars") or 0)) for p in pos)
                equity = bal + at_risk
                start_equity = equity if start_equity is None else start_equity
                state = E.RiskState(min(lim.bankroll, equity), day_pnl=equity - start_equity, open_risk=at_risk,
                                    open_orders=len(await client.resting_orders()))
                result["cancelled"] += await cancel_stale(client, settings.stale_order_seconds)
                if state.halted(lim):
                    await notifier.send(f"[{sport}] daily loss limit reached ({state.day_pnl:+.2f}). No new orders today.")
                    result["status"] = "halted"
                    break
            s = await scan(sport, settings, client=client, state=state, verbose=verbose, **scan_kw)
            if verbose:
                say(render_scan(s))
            for o in s["opportunities"]:
                coid = ORDER_PREFIX + uuid.uuid4().hex[:20]
                rec = dict(o, client_order_id=coid, state="proposed")
                if settings.paper_mode:
                    rec["state"] = "paper"
                    _ledger("paper", rec)
                    result["orders"].append(rec)
                    continue
                book = (await client.orderbooks([o["ticker"]])).get(o["ticker"])        # the price must still be there
                ask = book.best_ask(o["side"]) if book else None
                if o["route"] == "taker" and (ask is None or ask > Decimal(o["price"])):
                    rec.update(state="skipped", note="price moved away before the order was sent")
                    _ledger(settings.env, rec)
                    result["orders"].append(rec)
                    continue
                try:
                    kw = dict(time_in_force="immediate_or_cancel") if o["route"] == "taker" else dict(
                        post_only=True, expiration_ts=int(time.time() + settings.stale_order_seconds))
                    resp = await client.create_order(o["ticker"], o["side"], o["contracts"], o["price"], client_order_id=coid, **kw)
                    order = resp.get("order") or resp
                    rec.update(state=str(order.get("status", "sent")), order_id=order.get("order_id"))
                    await notifier.send(f"[{sport}] {o['route']} {o['side'].upper()} {o['contracts']} x {o['player']} {int(o['line'])}+ {o['stat']} "
                                        f"@ {o['price']} (net EV {o['net_ev_pct']:+.1f}%) -> {rec['state']}")
                except (KalshiError, SafetyError) as e:
                    rec.update(state="rejected", note=str(e))
                _ledger(settings.env, rec)
                result["orders"].append(rec)
            if combos and s["combos"] and not settings.paper_mode:
                ct = ComboTrader(client)
                cols = await ct.collections()
                for c in s["combos"][:2]:
                    legs = [{k: l[k] for k in ("market_ticker", "event_ticker", "side")} for l in c["legs"]]
                    col = ct.pick_collection(cols, legs)
                    if col is None or c["contracts"] <= 0:
                        continue
                    r = await ct.execute(col["collection_ticker"], legs, c["contracts"], c["max_fair_price"])
                    result["combos"].append(asdict(r))
                    _ledger(settings.env, dict(kind="combo", **asdict(r)))
                    await notifier.send(f"[{sport}] combo {r.status}: {r.detail}")
            result["cycles"] += 1
            if cycle + 1 < cycles:
                await sleep(interval_s)
        return result
    finally:
        if own:
            await client.aclose()
