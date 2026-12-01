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
from ..signals import sharp_consensus as SC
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


# ====================================================================================================================
# Sharp sportsbook consensus signal (--signal sharp_consensus)
# ====================================================================================================================
async def list_markets(client: KalshiClient, sport: str, today: dt.date, days_ahead: int):
    """Open Kalshi prop markets for upcoming games: [(market, stat, protected, (date, away, home))], series info, skipped."""
    series = await client.prop_series(sport)
    mk, info, skipped = [], {}, []
    for s in series:
        stat, prot = kh.series_stat(sport, s.ticker)
        if stat is None:
            continue
        info[s.ticker] = s
        try:
            listed = await client.markets(series_ticker=s.ticker)
        except KalshiError as e:
            skipped.append(f"{s.ticker} ({e.code})")
            continue
        for m in listed:
            g = split_game_code(sport, m.game_code)
            if g is None or not (0 <= (g[0].date() - today).days <= days_ahead) or m.status not in ("active", "open"):
                continue
            mk.append((m, stat, prot, (g[0].date(), g[1], g[2])))
    return mk, info, skipped, len(series)


def _why_group(why: str) -> str:
    if why.startswith("no book line at exactly"):
        return "no sportsbook line at exactly this threshold (never matched to a neighbouring line)"
    if why.startswith("only "):
        return "fewer than the minimum number of books on the exact line"
    if why.startswith("books disagree"):
        return "books disagree (stale or bad line)"
    return why or "no match"


def _threshold(m, stat) -> int | None:
    if m.floor_strike is None:
        return 1 if stat == "td" else None
    return int(np.ceil(float(m.floor_strike)))


def _team_of(m, away: str, home: str) -> str:
    code = m.player_code.upper()
    for t in sorted((away, home), key=len, reverse=True):
        if code.startswith(t):
            return t
    return ""


async def get_sharp(sport: str, settings, mk: list, *, quotes: list | None = None, transport=None, until: float | None = None) -> SC.SharpBook:
    """Sportsbook quotes -> consensus. Source order: quotes handed in, a saved fixture, the live API, a labelled mock."""
    meta = {}
    if quotes is not None:
        source = "provided"
    elif settings.odds_fixture:
        quotes, source = SC.load_fixture(settings.odds_fixture, sport), "fixture"
    elif settings.odds_api_key:
        quotes, meta = await SC.fetch_quotes(sport, settings.odds_api_key, regions=settings.odds_regions, bookmakers=settings.odds_bookmakers,
                                             transport=transport, until=until)
        source = "the-odds-api"
    else:
        names = {v: k for k, v in SC.TEAM_NAMES[sport].items()}
        contracts = []
        for m, stat, prot, (day, away, home) in mk:
            n = _threshold(m, stat)
            if prot or n is None or not m.yes_bid or not m.yes_ask or m.yes_ask >= 1 or float(m.yes_ask - m.yes_bid) > 0.10 or stat not in SC.MARKETS[sport].values():
                continue
            if not 0.08 <= float(m.yes_bid + m.yes_ask) / 2 <= 0.92:
                continue
            start = dt.datetime.combine(day, dt.time(23, 0), SC.ET).astimezone(dt.timezone.utc).isoformat().replace("+00:00", "Z")
            contracts.append(dict(away_name=names[away], home_name=names[home], commence=start, player=m.title.split(":")[0].strip(), stat=stat,
                                  threshold=n, mid=float(m.yes_bid + m.yes_ask) / 2))
        quotes, source = [q for ev in SC.mock_events(sport, contracts) for q in SC.parse_event(sport, ev)], "mock"
    fair = SC.consensus(quotes, method=settings.devig_method, min_books=settings.min_books, max_std=settings.max_book_std)
    return SC.SharpBook(fair, source, dict(meta, quotes=len(quotes), books=sorted({q.book for q in quotes})))


def load_corr(sport: str, fit: bool = True) -> CorrelationModel | None:
    """The measured same-game correlations, from the saved table or (once) fitted from the game logs."""
    f = ROOT / "reports" / f"corr_{sport}.json"
    cm = CorrelationModel.from_json(f)
    if cm is None and fit:
        X = build_features(load_logs(sport), sport)
        cm = CorrelationModel(sport).fit(X[X.minutes.notna()])
        cm.to_json(f)
    return cm


async def scan_sharp(sport: str, settings, *, client: KalshiClient | None = None, quotes: list | None = None, sharp: SC.SharpBook | None = None,
                     injuries: pd.DataFrame | None = None, corr: CorrelationModel | None | bool = None, allow_protected: bool = False,
                     days_ahead: int = 2, today: dt.date | None = None, now: float | None = None, state: E.RiskState | None = None,
                     skip_tickers: set | None = None, odds_transport=None, verbose: bool = True) -> dict:
    """Price Kalshi props from the sportsbook consensus and route each one: MAKER, TAKER or NO BET. Read-only."""
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    own = client is None
    client = client or KalshiClient(settings)
    lim = E.Limits.from_settings(settings)
    today = today or dt.datetime.now(SC.ET).date()
    now = time.time() if now is None else now
    try:
        mk, info, skipped, n_series = await list_markets(client, sport, today, days_ahead)
        games = {g for *_, g in mk}
        say(f"{sport.upper()}: {n_series} prop series, {len(mk)} open markets across {len(games)} games")
        out = dict(sport=sport, env=settings.env, signal="sharp_consensus", at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                   series=n_series, markets=len(mk), games=len(games), source="none", books=[], matched=0, rows=[], opportunities=[],
                   unmatched={}, combos=[], notes=[], devig=settings.devig_method, min_books=settings.min_books)
        if skipped:
            out["notes"].append("could not list: " + ", ".join(skipped) + ". Wait a minute and scan again.")
        if not mk:
            out["notes"].append("no open player prop markets for upcoming games right now")
            return out
        if sharp is None:
            sharp = await get_sharp(sport, settings, mk, quotes=quotes, transport=odds_transport)
        out["_sharp"] = sharp
        out["source"], out["books"] = sharp.source, sharp.meta.get("books", [])
        out["odds_meta"] = {k: v for k, v in sharp.meta.items() if k in ("events", "errors", "credits_remaining", "credits_used", "quotes")}
        if sharp.source == "mock":
            out["notes"].append("MOCK SPORTSBOOK DATA: no ODDS_API_KEY or fixture is set, so book prices were generated from Kalshi's own "
                                "midpoints. This shows the pipeline working; it says nothing about value and no real order may be placed from it.")
        for e in sharp.meta.get("errors", []):
            out["notes"].append(f"sportsbook feed problem: {e}")
        if injuries is None:
            try:
                injuries = load_injuries(sport)
            except Exception:
                injuries = pd.DataFrame(columns=["name_key", "status"])
        status = dict(zip(injuries.name_key, injuries.status)) if len(injuries) else {}

        why_not, cands = {}, []
        bump = lambda k: why_not.__setitem__(k, why_not.get(k, 0) + 1)
        for m, stat, prot, (day, away, home) in mk:
            if prot and not allow_protected:
                bump("protected market (compared only with --allow-protected)")
                continue
            n = _threshold(m, stat)
            if n is None:
                continue
            player = m.title.split(":")[0].strip()
            f, why = sharp.lookup(sport, day, away, home, player, stat, n)
            if f is None or not f.ok:
                bump(_why_group(why))
                continue
            cands.append((m, stat, prot, (day, away, home), n, player, f))
        out["matched"], out["unmatched"] = len(cands), dict(sorted(why_not.items(), key=lambda kv: -kv[1]))
        say(f"sportsbook source: {sharp.source}; contracts with a trusted consensus on the exact line: {len(cands)}")
        obs = await client.orderbooks([c[0].ticker for c in cands]) if cands else {}
        state = state or E.RiskState(lim.bankroll)
        cutoff = settings.cancel_before_tipoff_mins * 60
        legs = []
        for m, stat, prot, (day, away, home), n, player, f in cands:
            ob = obs.get(m.ticker)
            s = info[m.series_ticker]
            bb, ba = (ob.best_bid("yes"), ob.best_ask("yes")) if ob else (None, None)
            rec = dict(ticker=m.ticker, event_ticker=m.event_ticker, player=player, stat=stat, line=n, market="PROTECTED" if prot else "standard",
                       books=f.n_books, book_std=round(f.std, 4), fair=round(f.p_yes, 4), yes_bid=float(bb) if bb is not None else None,
                       yes_ask=float(ba) if ba is not None else None, fee_type=s.fee_type, fee_multiplier=str(s.fee_multiplier), game=m.game_code,
                       key=[f.sport, f.date.isoformat(), f.away, f.home, f.key, f.stat, f.threshold], commence=f.commence, action="NO BET",
                       side="", route="", price=None, contracts=0, stake=0.0, net_ev_pct=None, reasons=[])
            inj = status.get(norm_name(player), "")
            if ob is None or (bb is None and ba is None):
                rec["reasons"] = ["no order book"]
            elif sharp.real and f.commence and f.commence - now <= cutoff:
                rec["reasons"] = [f"inside {settings.cancel_before_tipoff_mins:.0f} minutes of the start (or already started): pre-game only"]
            elif inj in BLOCK:
                rec["reasons"] = [BLOCK[inj]]
            elif skip_tickers and m.ticker in skip_tickers:
                rec["reasons"] = ["an order from this bot is already resting on this market"]
            else:
                gap = settings.protected_exit_rate * (1 - f.p_yes) if prot else 0.0
                o = E.route(m.ticker, f.p_yes, ob, fee_type=s.fee_type, multiplier=s.fee_multiplier, lim=lim, state=state, game=m.game_code,
                            player=f.key, protected=prot, protected_gap=gap, protected_haircut=settings.protected_haircut if prot else 0.0,
                            uncertainty=settings.consensus_se_shade * f.se)[0]
                rec.update(side=o.side, route=o.route, price=str(o.price), contracts=o.contracts, stake=round(o.stake, 2),
                           net_ev_pct=round(o.net_ev_pct, 2), fee=str(o.fee), p_side=round(o.p_model, 4), reasons=list(o.reasons))
                if o.ok:
                    state.add(m.game_code, f.key, o.stake)
                    rec["action"] = f"{o.route.upper()} {o.side.upper()} @ {float(o.price) * 100:.0f}c"
                    out["opportunities"].append(rec)
                if ba is not None and inj not in BLOCK:
                    legs.append(Leg(m.game_code, _team_of(m, away, home), f.key, stat, "yes", "*", f.p_yes, ticker=m.ticker,
                                    event_ticker=m.event_ticker, price=float(ba), label=f"{player} {n}+ {stat}"))
            out["rows"].append(rec)
        out["rows"].sort(key=lambda r: (r["action"] == "NO BET", -(r["net_ev_pct"] if r["net_ev_pct"] is not None else -1e9)))

        if corr is None:
            corr = load_corr(sport, fit=False)
        if corr and len(legs) >= 2:                                          # sharp marginals + measured correlation -> joint fair value
            for l in legs:
                l.position = corr.positions.get(l.player_id, "*") if corr.by_position else "*"
            for c in CB.sharp_combos(legs, corr, lim, top=5, pool=16, min_lift=1.05):
                out["combos"].append(dict(legs=[dict(market_ticker=l.ticker, event_ticker=l.event_ticker, side=l.side, label=l.label) for l in c.legs],
                                          joint_p=round(c.joint_p, 4), if_independent=round(c.indep_p, 4), lift=round(c.lift, 3),
                                          legs_cost_product=round(c.reference_price, 4) if c.reference_price else None,
                                          max_fair_price=str(c.max_fair_price), contracts=c.contracts, notes=c.notes))
        elif not corr:
            out["notes"].append("no saved correlation table (reports/corr_%s.json): combos skipped" % sport)
        out["client"] = dict(client.stats)
        return out
    finally:
        if own:
            await client.aclose()


def render_sharp(r: dict, top: int = 25) -> str:
    L = [f"\n=== {r['sport'].upper()} scan, signal: sharp sportsbook consensus, Kalshi {r['env'].upper()} at {r['at']} (read-only) ===",
         f"sportsbook source: {r['source'].upper()}   books: {', '.join(r['books']) or 'none'}   devig: {r['devig']}   minimum books: {r['min_books']}"]
    om = r.get("odds_meta") or {}
    if om.get("credits_remaining") is not None:
        L.append(f"Odds API credits remaining: {om['credits_remaining']} (used {om.get('credits_used')})")
    L.append(f"Kalshi: {r['series']} series, {r['markets']} open markets, {r['games']} games   contracts with a trusted exact-line consensus: {r['matched']}")
    for n in r["notes"]:
        L.append("note: " + n)
    if r["unmatched"]:
        L.append("not priced: " + "; ".join(f"{v} x {k}" for k, v in list(r["unmatched"].items())[:6]))
    rows = r["rows"][:top]
    if rows:
        c = lambda x: "-" if x is None else f"{x * 100:.0f}"
        L.append("")
        L.append(f"{'Ticker':44} | {'Player & Stat':30} | {'Books':5} | {'Sharp Fair':10} | {'Kalshi Bid/Ask':14} | {'Best Action':20} | {'Net EV%':7} | Suggested Stake")
        L.append("-" * 168)
        for o in rows:
            who = f"{o['player'][:19]} {o['line']}+ {o['stat']}" + (" [P]" if o["market"] == "PROTECTED" else "")
            ev = "" if o["net_ev_pct"] is None else f"{o['net_ev_pct']:+.1f}%"
            stake = f"${o['stake']:.2f} ({o['contracts']} contracts)" if o["action"] != "NO BET" else (o["reasons"][0][:60] if o["reasons"] else "")
            L.append(f"{o['ticker'][:44]:44} | {who[:30]:30} | {o['books']:>5} | {o['fair'] * 100:>8.1f}c  | {c(o['yes_bid']):>5}c / {c(o['yes_ask']):>3}c  | "
                     f"{o['action'][:20]:20} | {ev:>7} | {stake}")
        if len(r["rows"]) > top:
            L.append(f"... {len(r['rows']) - top} more rows in data/scan_{r['sport']}.json")
    n = len(r["opportunities"])
    L.append("")
    L.append(f"actions: {n} ({sum(o['route'] == 'maker' for o in r['opportunities'])} maker, {sum(o['route'] == 'taker' for o in r['opportunities'])} taker), "
             f"suggested stake ${sum(o['stake'] for o in r['opportunities']):.2f}" if n else "actions: none. NO BET on this slate.")
    if r["combos"]:
        L.append("combos (book fair values joined by measured correlation; a quote is accepted only at or below the walk-away price):")
        for c in r["combos"]:
            L.append(f"  {' + '.join(l['label'] for l in c['legs'])}: joint fair {c['joint_p'] * 100:.1f}c (independent {c['if_independent'] * 100:.1f}c, "
                     f"lift {c['lift']:.2f}), walk away above ${c['max_fair_price']}")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ resting maker orders
def _resting_file(env: str):
    return DATA / f"resting_{env}.json"


def load_resting(env: str) -> list[dict]:
    f = _resting_file(env)
    try:
        return json.loads(f.read_text()) if f.exists() else []
    except ValueError:
        return []


def save_resting(env: str, resting: list[dict]) -> None:
    DATA.mkdir(exist_ok=True)
    _resting_file(env).write_text(json.dumps(resting, indent=1))


def _fair_for(sharp: SC.SharpBook, key: list):
    k = (key[0], dt.date.fromisoformat(key[1]), *key[2:6], int(key[6]))
    return sharp.fair.get(k)


async def cancel_stale_orders(client: KalshiClient | None, resting: list[dict], sharp: SC.SharpBook, *, now: float | None = None,
                              fair_drop: float = 0.015, before_tipoff_s: float = 900.0, paper: bool = False) -> tuple[list[dict], list[dict]]:
    """Pull resting maker bids that are no longer safe. Returns (kept, cancelled). A bid is cancelled when

     * the game starts within `before_tipoff_s` (late scratches are announced then, and a resting bid is what gets hit);
     * the books no longer give a trusted price for that exact line (pulled off the board, fewer than the minimum number
       of books, or the books now disagree): that is what injury and lineup news looks like from here;
     * the fair value of the side we are bidding for has fallen by `fair_drop` (1.5c) or more since the bid was posted.

    Each record needs: order_id, side, p_fair (fair value of that side when posted), key (the contract), commence."""
    now = time.time() if now is None else now
    kept, gone = [], []
    for o in resting:
        f = _fair_for(sharp, o["key"])
        why = ""
        if o.get("commence") and now >= float(o["commence"]) - before_tipoff_s:
            why = f"within {before_tipoff_s / 60:.0f} minutes of the start"
        elif f is None:
            why = "books pulled the line off the board"
        elif not f.ok:
            why = "no trusted consensus any more: " + f.reason
        else:
            p_now = f.p_yes if o["side"] == "yes" else 1 - f.p_yes
            if p_now <= float(o["p_fair"]) - fair_drop + 1e-9:
                why = f"fair value fell {(float(o['p_fair']) - p_now) * 100:.1f}c ({float(o['p_fair']) * 100:.1f}c -> {p_now * 100:.1f}c)"
        if not why:
            kept.append(o)
            continue
        rec = dict(o, cancel_reason=why, cancelled_at=now)
        if not paper and client is not None:
            try:
                await client.cancel_order(o["order_id"])
            except (KalshiError, SafetyError) as e:                      # already filled or gone: it is no longer resting either way
                rec["cancel_note"] = str(e)
        gone.append(rec)
    return kept, gone


async def trade_sharp(sport: str, settings, *, cli_env: str = "demo", confirm_live: bool = False, cycles: int = 1, interval_s: float | None = None,
                      client: KalshiClient | None = None, notifier: Notifier | None = None, combos: bool = False, sleep=asyncio.sleep,
                      verbose: bool = True, quote_feed=None, **scan_kw) -> dict:
    """Maker-first trading on the sharp consensus. Each cycle: reconcile with the exchange, re-read the sportsbooks, pull
    any resting bid that is no longer safe, then place new orders. `quote_feed(cycle)` may supply quotes (tests)."""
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
    paper = settings.paper_mode
    env = "paper" if paper else settings.env
    mode = "PAPER (no orders sent)" if paper else f"{settings.env.upper()} orders"
    say(f"trade mode: {mode}, signal: sharp consensus")
    lim = E.Limits.from_settings(settings)
    interval_s = settings.consensus_poll_seconds if interval_s is None else interval_s
    result = dict(status="ok", mode=mode, orders=[], cancelled=[], combos=[], cycles=0)
    resting = [] if paper else load_resting(env)
    try:
        state, start_equity = E.RiskState(lim.bankroll), None
        for cycle in range(cycles):
            if not paper:
                bal = float(await client.balance())
                pos = await client.positions()
                at_risk = sum(abs(float(p.get("market_exposure_dollars") or 0)) for p in pos)
                equity = bal + at_risk
                start_equity = equity if start_equity is None else start_equity
                live = await client.resting_orders()
                ids = {o.get("order_id") for o in live}
                resting = [o for o in resting if o["order_id"] in ids]         # filled or cancelled elsewhere: no longer ours to manage
                state = E.RiskState(min(lim.bankroll, equity), day_pnl=equity - start_equity, open_risk=at_risk, open_orders=len(live))
            kw = dict(scan_kw)
            if quote_feed is not None:
                kw["quotes"] = quote_feed(cycle)
            s = await scan_sharp(sport, settings, client=client, state=state, skip_tickers={o["ticker"] for o in resting}, verbose=verbose, **kw)
            sharp = s.get("_sharp")
            if verbose:
                say(render_sharp(s))
            if sharp is not None and resting:                                 # ---- adverse-selection guard, before anything new
                resting, gone = await cancel_stale_orders(client, resting, sharp, fair_drop=settings.cancel_fair_drop,
                                                          before_tipoff_s=settings.cancel_before_tipoff_mins * 60, paper=paper,
                                                          now=scan_kw.get("now"))
                for g in gone:
                    _ledger(env, dict(g, state="cancelled"))
                    await notifier.send(f"[{sport}] pulled resting {g['side'].upper()} bid on {g['ticker']}: {g['cancel_reason']}")
                result["cancelled"] += gone
            if not paper and state.halted(lim):
                await notifier.send(f"[{sport}] daily loss limit reached ({state.day_pnl:+.2f}). No new orders today.")
                result["status"] = "halted"
                save_resting(env, resting)
                break
            if sharp is not None and not sharp.real and settings.env == "prod" and not paper:
                say("REFUSED: production orders need real sportsbook prices (set ODDS_API_KEY). Nothing was sent.")
                result.update(status="refused", reason="mock sportsbook data")
                break
            for o in s["opportunities"]:
                coid = ORDER_PREFIX + uuid.uuid4().hex[:20]
                rec = dict(o, client_order_id=coid, state="proposed", source=s["source"])
                track = dict(order_id=coid, client_order_id=coid, ticker=o["ticker"], side=o["side"], price=o["price"], contracts=o["contracts"],
                             p_fair=o["p_side"], key=o["key"], commence=o["commence"])
                if paper:
                    rec["state"] = "paper"
                    if o["route"] == "maker":
                        resting.append(track)
                    _ledger(env, rec)
                    result["orders"].append(rec)
                    continue
                book = (await client.orderbooks([o["ticker"]])).get(o["ticker"])        # the book must still look the way it did
                ask, px = (book.best_ask(o["side"]) if book else None), Decimal(o["price"])
                if (o["route"] == "taker" and (ask is None or ask > px)) or (o["route"] == "maker" and ask is not None and ask <= px):
                    rec.update(state="skipped", note="the market moved before the order was sent")
                    _ledger(env, rec)
                    result["orders"].append(rec)
                    continue
                try:
                    if o["route"] == "taker":
                        okw = dict(time_in_force="immediate_or_cancel")
                    else:                                                   # the exchange itself cancels the bid at the cutoff, even if this bot is down
                        okw = dict(post_only=True)
                        if sharp is not None and sharp.real and o["commence"]:
                            okw["expiration_ts"] = int(o["commence"] - settings.cancel_before_tipoff_mins * 60)
                    resp = await client.create_order(o["ticker"], o["side"], o["contracts"], o["price"], client_order_id=coid, **okw)
                    order = resp.get("order") or resp
                    rec.update(state=str(order.get("status", "sent")), order_id=order.get("order_id"))
                    if o["route"] == "maker" and rec["state"] in ("resting", "sent", "open"):
                        resting.append(dict(track, order_id=order.get("order_id") or coid))
                    await notifier.send(f"[{sport}] {o['route']} {o['side'].upper()} {o['contracts']} x {o['player']} {o['line']}+ {o['stat']} "
                                        f"@ {o['price']} (fair {o['fair'] * 100:.1f}c from {o['books']} books, net EV {o['net_ev_pct']:+.1f}%) -> {rec['state']}")
                except (KalshiError, SafetyError) as e:
                    rec.update(state="rejected", note=str(e))
                _ledger(env, rec)
                result["orders"].append(rec)
            if combos and s["combos"] and not paper and sharp is not None and sharp.real:
                ct = ComboTrader(client)
                cols = await ct.collections()
                for c in s["combos"][:2]:
                    legs = [{k: l[k] for k in ("market_ticker", "event_ticker", "side")} for l in c["legs"]]
                    col = ct.pick_collection(cols, legs)
                    if col is None or c["contracts"] <= 0:
                        continue
                    r = await ct.execute(col["collection_ticker"], legs, c["contracts"], c["max_fair_price"])
                    result["combos"].append(asdict(r))
                    _ledger(env, dict(kind="combo", **asdict(r)))
                    await notifier.send(f"[{sport}] combo {r.status}: {r.detail}")
            if not paper:
                save_resting(env, resting)
            result["cycles"] += 1
            if cycle + 1 < cycles:
                await sleep(interval_s)
        result["resting"] = resting
        return result
    finally:
        if own:
            await client.aclose()
