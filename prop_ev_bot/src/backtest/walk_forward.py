"""Walk-forward backtest against real Kalshi prices.

Time only moves forward. For each fold the models are fitted on games before the fold (with calibration on the last part
of that window), then asked for probabilities on the fold's markets, which are then traded with the live EV engine at the
price a taker really paid on Kalshi before the game. Reported: log loss and Brier for the model and for the market on
the same markets, calibration, fee-adjusted return, closing-line value and the worst drawdown.

Things this does not do, so the numbers are read correctly:
 * markets on players who did not play are skipped (Kalshi settles those at the pre-game price: no gain or loss);
 * each market is assumed to have `book_size` contracts at the observed price; resting (maker) orders are not simulated
   because their fills cannot be known from trade prints;
 * a market whose last YES print and last NO print add to less than $1 has a stale print: it is scored, not traded;
 * with no Kalshi history on disk the market is SIMULATED from a naive baseline. That run checks the plumbing only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from decimal import Decimal

import numpy as np
import pandas as pd

from ..data import kalshi_history as kh
from ..data.common import ROOT, STATS
from ..features.pipeline import build_features, feature_columns
from ..kalshi.client import OrderBook
from ..models import prop_model as M
from ..models.blend import MarketBlend, market_mid
from ..strategy import ev_engine as E

FEE_TYPE = {"KXNFLANYTD": "quadratic_with_maker_fees"}       # taker fee is the same formula; kept for the record


@dataclass
class Config:
    fold_days: int = 30
    min_train_days: int = 150
    calib_frac: float = 0.2
    slippage: float = 0.0            # dollars per contract paid above the observed taker price
    book_size: int = 200
    params: dict | None = None
    stats: list | None = None
    max_folds: int | None = None
    verbose: bool = True


def prepare(sport: str, logs: pd.DataFrame | None = None, seasons=None) -> tuple[pd.DataFrame, list[str]]:
    """Logs -> pre-game lines and injury lists attached -> features."""
    avail = None
    if logs is None:
        if sport == "nba":
            from ..data import nba_loader
            logs = kh.attach_lines(nba_loader.load_logs(seasons), kh.game_lines("nba"))
            avail = nba_loader.historical_injuries(sorted(logs.season.unique()))
        else:
            from ..data import nfl_loader
            logs = nfl_loader.load_logs(seasons)
    X = build_features(logs, sport, avail)
    return X, feature_columns(X, sport)


def simulated_market(T: pd.DataFrame, sport: str, seed: int = 0) -> pd.DataFrame:
    """A stand-in market for offline runs: a naive normal model on the player's last ten games, plus noise and a
    two-cent half-spread. It exists so the pipeline can be exercised without data; results on it mean nothing."""
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    days = np.sort(T.game_date.unique())
    d = T[T.game_date >= days[int(len(days) * 0.55)]]
    parts = []
    for stat in STATS[sport]:
        for line in M.LADDER[stat]:
            sd = d[f"{stat}_std10"].fillna(d[stat].std()).clip(lower=1.0)
            p = 1 - norm.cdf((line - 0.5 - d[f"{stat}_avg10"]) / sd)
            p = np.clip(p + rng.normal(0, 0.03, len(d)), 0.01, 0.99)
            keep = (p > 0.08) & (p < 0.92)
            x = d[keep]
            parts.append(pd.DataFrame({
                "ticker": "SIM-" + stat + "-" + x.game_id.astype(str) + "-" + x.player_id.astype(str) + f"-{line}", "series": "SIM" + stat.upper(),
                "stat": stat, "protected": False, "game": x.game_id.astype(str), "game_date": x.game_date.values, "player": x.player.values,
                "name_key": x.name_key.values, "line": float(line), "yes_cost": np.round(np.clip(p[keep] + 0.02, 0.02, 0.98), 2),
                "no_cost": np.round(np.clip(1 - p[keep] + 0.02, 0.02, 0.98), 2), "close": np.nan, "y": (x[stat] >= line).astype(int).values}))
    return pd.concat(parts, ignore_index=True)


def predict(X: pd.DataFrame, cols: list[str], H: pd.DataFrame, sport: str, cfg: Config) -> tuple[pd.DataFrame, list[dict]]:
    """Out-of-sample model probability for every market in H whose player has a feature row that day."""
    T = M.trainable(X, sport)
    rows = X[X.minutes.notna() & (X.games_played >= 5)].sort_values("minutes_avg10").drop_duplicates(["name_key", "game_date"], keep="last")
    H = H.assign(game_date=pd.to_datetime(H.game_date).astype("datetime64[ns]"))
    rows = rows.assign(game_date=rows.game_date.astype("datetime64[ns]"))
    J = H.merge(rows[["name_key", "game_date", "game_id", "team", "player_id", "position"] + cols], on=["name_key", "game_date"], how="inner")
    start = max(J.game_date.min(), T.game_date.min() + pd.Timedelta(days=cfg.min_train_days))
    edges = pd.date_range(start, J.game_date.max() + pd.Timedelta(days=1), freq=f"{cfg.fold_days}D").tolist()
    edges.append(J.game_date.max() + pd.Timedelta(days=1))
    out, folds = [], []
    for a, b in list(zip(edges[:-1], edges[1:]))[: cfg.max_folds]:
        test = J[(J.game_date >= a) & (J.game_date < b)]
        train = T[T.game_date < a]
        if test.empty or len(train) < 1000:
            continue
        models = M.fit_all(train, cols, sport, cfg.stats, cfg.params, cfg.calib_frac)
        info = dict(start=str(a.date()), end=str((b - pd.Timedelta(days=1)).date()), train_rows=int(len(train)), markets=int(len(test)))
        for stat, m in models.items():
            t = test[test.stat == stat]
            if t.empty:
                continue
            dist = m.distribution(t)
            t = t[["ticker", "series", "stat", "protected", "game", "game_date", "game_id", "team", "player", "player_id", "position", "line",
                   "yes_cost", "no_cost", "close", "y"]].copy()
            t["p_raw"] = m.prob_ge(None, t.line.to_numpy(float), calibrated=False, dist=dist)
            t["p_model"] = m.prob_ge(None, t.line.to_numpy(float), dist=dist)
            t["gap"] = M.protected_gap(t.p_model, m.exit_rate, m.exit_hit_ratio)
            t["fold"] = len(folds)
            out.append(t)
            info[stat] = dict(alpha=round(m.alpha, 4), exit_rate=round(m.exit_rate, 4), **{k: round(v, 5) for k, v in m.report.items()})
        folds.append(info)
        if cfg.verbose:
            print(f"  fold {info['start']} to {info['end']}: trained on {info['train_rows']:,} player-games, {info['markets']:,} markets", flush=True)
    P = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if len(P):
        P["p_mkt"] = market_mid(P.yes_cost, P.no_cost)
        P = add_blend(P)
    return P, folds


def add_blend(P: pd.DataFrame) -> pd.DataFrame:
    """`p_final`: the market's price moved toward the model by the weight the model had earned on EARLIER folds only.
    The first fold has no earlier evidence, so there the weight is zero and p_final is the market's price."""
    P = P.copy()
    P["p_final"], P["w_used"] = P.p_mkt, 0.0
    for k in sorted(P.fold.unique()):
        past, cur = P[P.fold < k], P.fold == k
        if past.empty:
            continue
        bl = MarketBlend().fit(past.stat, past.p_model, past.p_mkt, past.y, past.game_date)
        P.loc[cur, "p_final"] = bl.apply(P.loc[cur, "stat"].to_numpy(), P.loc[cur, "p_model"].to_numpy(), P.loc[cur, "p_mkt"].to_numpy())
        P.loc[cur, "w_used"] = P.loc[cur, "stat"].map(lambda s: bl.weight(s).used).to_numpy()
    return P


def _book(yes_cost, no_cost, size: int, slip: float) -> OrderBook:
    lv = lambda c: ((Decimal(str(round(1 - min(c + slip, 0.99), 2))), Decimal(size)),) if c == c else ()
    return OrderBook("", yes_bids=lv(no_cost), no_bids=lv(yes_cost))


def trade(P: pd.DataFrame, lim: E.Limits, cfg: Config, prob: str = "p_final") -> pd.DataFrame:
    """Run the live EV engine over the predictions, one day at a time, with the bankroll carried forward.
    prob="p_final" is the live rule (model weighted by what it has earned); prob="p_model" trades the model alone."""
    P = P.assign(p_model=P[prob])
    # A real book never offers YES and NO for less than $1 together. When the two last prints do, one of them is stale
    # and neither can be trusted as a price we could have paid, so those markets are scored but not traded.
    P = P[~(P.yes_cost.notna() & P.no_cost.notna() & (P.yes_cost + P.no_cost < 1.0 - 1e-9))]
    lim = replace(lim, maker_min_spread=9.0)                                 # takers only: see the module note
    need = 1 + lim.min_ev_pct / 100
    bank, bets = lim.bankroll, []
    for day, d in P.groupby("game_date", sort=True):
        L = replace(lim, bankroll=bank)
        st = E.RiskState(bank)
        quick = np.maximum(d.p_model / d.yes_cost.fillna(9), (1 - d.p_model) / d.no_cost.fillna(9))
        cands = []
        for r in d[quick >= need].itertuples(index=False):
            book = _book(r.yes_cost, r.no_cost, cfg.book_size, cfg.slippage)
            kw = dict(fee_type=FEE_TYPE.get(r.series, "quadratic"), lim=L, game=r.game, player=r.player_id, protected=bool(r.protected), protected_gap=float(r.gap))
            o = E.evaluate(r.ticker, float(r.p_model), book, state=E.RiskState(bank), **kw)[0]
            if o.ok:
                cands.append((o.net_ev_pct, r, book, kw))
        for _, r, book, kw in sorted(cands, key=lambda c: -c[0]):
            o = E.evaluate(r.ticker, float(r.p_model), book, state=st, **kw)[0]
            if not o.ok:
                continue
            st.add(r.game, r.player_id, o.stake)
            win = (o.side == "yes") == bool(r.y)
            n, px, fee = o.contracts, float(o.avg_price), float(o.fee)
            pnl = n * (1 - px) - fee if win else -(n * px + fee)
            close = (r.close if o.side == "yes" else 1 - r.close) if r.close == r.close else np.nan
            bets.append(dict(game_date=day, ticker=r.ticker, stat=r.stat, player=r.player, line=r.line, side=o.side, price=px, contracts=n,
                             fee=fee, stake=o.stake, p_model=o.p_model, break_even=o.break_even, ev_pct=o.net_ev_pct, win=int(win), pnl=pnl,
                             clv=close - px, bankroll_before=bank))
        bank += sum(b["pnl"] for b in bets if b["game_date"] == day)
    return pd.DataFrame(bets)


def _calibration(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    return [dict(bin=f"{i / bins:.1f}-{(i + 1) / bins:.1f}", n=int((b == i).sum()), predicted=round(float(p[b == i].mean()), 4),
                 happened=round(float(y[b == i].mean()), 4)) for i in range(bins) if (b == i).sum() >= 30]


def _bets(B: pd.DataFrame, lim: E.Limits) -> dict:
    if B.empty:
        return dict(n=0)
    daily = B.groupby("game_date").agg(pnl=("pnl", "sum"), stake=("stake", "sum"))
    roi = B.pnl.sum() / B.stake.sum()
    se = float(np.sqrt(((daily.pnl - roi * daily.stake) ** 2).sum()) / daily.stake.sum())
    curve = lim.bankroll + daily.pnl.cumsum()
    peak = np.maximum.accumulate(np.concatenate([[lim.bankroll], curve.to_numpy()]))
    dd = float(((peak[1:] - curve.to_numpy()) / peak[1:]).max())
    c = B.clv.dropna()
    return dict(n=int(len(B)), days=int(len(daily)), win_rate=round(float(B.win.mean()), 4), avg_price=round(float(B.price.mean()), 4),
                avg_break_even=round(float(B.break_even.mean()), 4), expected_ev_pct=round(float((B.ev_pct * B.stake).sum() / B.stake.sum()), 2),
                staked=round(float(B.stake.sum()), 2), fees=round(float(B.fee.sum()), 2), pnl=round(float(B.pnl.sum()), 2),
                roi_pct=round(roi * 100, 2), roi_se_pct=round(se * 100, 2), t_stat=round(roi / se, 2) if se > 0 else None,
                final_bankroll=round(float(curve.iloc[-1]), 2), max_drawdown_pct=round(dd * 100, 2),
                clv_n=int(len(c)), clv_cents=round(float(c.mean() * 100), 2) if len(c) else None,
                clv_beat_close_pct=round(float((c > 0).mean() * 100), 1) if len(c) else None,
                by_stat={s: dict(n=int(len(g)), roi_pct=round(float(g.pnl.sum() / g.stake.sum() * 100), 2), pnl=round(float(g.pnl.sum()), 2))
                         for s, g in B.groupby("stat")},
                by_side={s: dict(n=int(len(g)), roi_pct=round(float(g.pnl.sum() / g.stake.sum() * 100), 2)) for s, g in B.groupby("side")})


def summarise(P: pd.DataFrame, B: pd.DataFrame, lim: E.Limits, simulated: bool, folds: list[dict], sport: str,
              B_model: pd.DataFrame | None = None) -> dict:
    mkt = P.p_mkt.to_numpy(float)
    y = P.y.to_numpy(float)
    score = lambda idx: dict(markets=int(idx.sum()), logloss_model=round(M.log_loss(P.p_model[idx], y[idx]), 5),
                             logloss_raw=round(M.log_loss(P.p_raw[idx], y[idx]), 5), logloss_market=round(M.log_loss(mkt[idx], y[idx]), 5),
                             brier_model=round(M.brier(P.p_model[idx], y[idx]), 5), brier_market=round(M.brier(mkt[idx], y[idx]), 5))
    res = dict(sport=sport, simulated_market=simulated, first=str(P.game_date.min().date()), last=str(P.game_date.max().date()),
               overall=score(np.ones(len(P), bool)), by_stat={s: score((P.stat == s).to_numpy()) for s in sorted(P.stat.unique())},
               calibration=_calibration(P.p_model.to_numpy(float), y), folds=folds,
               limits=dict(min_ev_pct=lim.min_ev_pct, kelly_fraction=lim.kelly_fraction, max_trade_pct=lim.max_trade_pct,
                           max_game_pct=lim.max_game_pct, max_daily_loss_pct=lim.max_daily_loss_pct, start_bankroll=lim.bankroll))
    final = MarketBlend().fit(P.stat, P.p_model, P.p_mkt, P.y, P.game_date)       # what a scan run today would use
    res["blend"] = {k: dict(fitted=round(v.w, 4), se=round(v.se, 4) if np.isfinite(v.se) else None, used=round(v.used, 4), markets=v.n)
                    for k, v in final.weights.items()}
    res["overall"]["logloss_final"] = round(M.log_loss(P.p_final, y), 5)
    res["bets"] = _bets(B, lim)
    res["bets_model_alone"] = _bets(B_model, lim) if B_model is not None else None
    return res


def render(r: dict) -> str:
    o, L = r["overall"], []
    L.append(f"\n=== {r['sport'].upper()} walk-forward backtest, {r['first']} to {r['last']} ===")
    L.append("MARKET: " + ("SIMULATED (no Kalshi history found). Plumbing check only: these numbers say nothing about edge."
                            if r["simulated_market"] else "real Kalshi pre-game taker prices"))
    L.append(f"markets scored: {o['markets']:,}   (lower is better for both scores)")
    L.append(f"  {'':10}{'log loss':>10}{'Brier':>10}")
    L.append(f"  {'model':10}{o['logloss_model']:>10.4f}{o['brier_model']:>10.4f}")
    L.append(f"  {'market':10}{o['logloss_market']:>10.4f}{o['brier_market']:>10.4f}")
    L.append(f"  model before calibration: log loss {o['logloss_raw']:.4f}")
    L.append("  by stat (log loss model / market):  " + "   ".join(f"{s} {v['logloss_model']:.4f}/{v['logloss_market']:.4f}" for s, v in r["by_stat"].items()))
    L.append("  calibration (predicted -> happened): " + "  ".join(f"{c['predicted']:.2f}->{c['happened']:.2f}" for c in r["calibration"]))
    if "logloss_final" in o:
        L.append(f"  after weighting the model by what it had earned against the price: log loss {o['logloss_final']:.4f}")
    L.append("model weight against the market price (fitted, standard error -> weight the bot uses):")
    for k, v in r.get("blend", {}).items():
        L.append(f"  {'all stats' if k == '*' else k:10} {v['fitted']:+.3f}  se {v['se'] if v['se'] is not None else 'n/a'}  -> {v['used']:.3f}   ({v['markets']:,} markets)")
    L.append("--- live rule: model weighted by what it has earned ---")
    L += _render_bets(r["bets"], r)
    if r.get("bets_model_alone") is not None:
        L.append("--- for comparison only: betting the model as if the market price carried no information ---")
        L += _render_bets(r["bets_model_alone"], r)
    return "\n".join(L)


def _render_bets(b: dict, r: dict) -> list[str]:
    L = []
    if not b.get("n"):
        return ["bets: none cleared the fee-adjusted minimum (NO BET)"]
    L.append(f"bets placed: {b['n']:,} on {b['days']} days   won {b['win_rate'] * 100:.1f}%   needed {b['avg_break_even'] * 100:.1f}% (average break-even after fees)")
    L.append(f"staked ${b['staked']:,.2f}   fees ${b['fees']:,.2f}   net ${b['pnl']:+,.2f}")
    L.append(f"fee-adjusted ROI: {b['roi_pct']:+.2f}% of money staked  (standard error {b['roi_se_pct']:.2f} points, t = {b['t_stat']})   expected {b['expected_ev_pct']:+.2f}%")
    L.append(f"bankroll ${r['limits']['start_bankroll']:,.0f} -> ${b['final_bankroll']:,.2f}   worst drawdown {b['max_drawdown_pct']:.1f}%")
    if b["clv_n"]:
        L.append(f"closing-line value: {b['clv_cents']:+.2f} cents per contract over {b['clv_n']:,} bets; {b['clv_beat_close_pct']:.0f}% bought below the close")
    else:
        L.append("closing-line value: no closing prices available")
    L.append("  by stat: " + "   ".join(f"{s} {v['n']} bets {v['roi_pct']:+.1f}%" for s, v in b["by_stat"].items()))
    L.append("  by side: " + "   ".join(f"{s} {v['n']} bets {v['roi_pct']:+.1f}%" for s, v in b["by_side"].items()))
    return L


def run(sport: str, settings=None, cfg: Config | None = None, X: pd.DataFrame | None = None, cols: list[str] | None = None,
        history: pd.DataFrame | None = None, save: bool = True) -> dict:
    cfg = cfg or Config()
    lim = E.Limits.from_settings(settings) if settings is not None else E.Limits()
    if X is None:
        if cfg.verbose:
            print(f"loading {sport.upper()} game logs and building features ...", flush=True)
        X, cols = prepare(sport)
    H = kh.load(sport) if history is None else history
    simulated = H.empty
    if simulated:
        H = simulated_market(M.trainable(X, sport), sport)
    P, folds = predict(X, cols, H, sport, cfg)
    if P.empty:
        raise RuntimeError("no market could be matched to a player-game with enough history")
    B = trade(P, lim, cfg)
    B_model = trade(P, lim, cfg, prob="p_model")
    res = summarise(P, B, lim, simulated, folds, sport, B_model)
    if save:
        out = ROOT / "reports"
        out.mkdir(exist_ok=True)
        (out / f"backtest_{sport}.json").write_text(json.dumps(res, indent=1))
        (ROOT / "data").mkdir(exist_ok=True)
        P.drop(columns=["position"]).to_parquet(ROOT / "data" / f"backtest_{sport}_predictions.parquet", index=False)
        if len(B):
            B.to_parquet(ROOT / "data" / f"backtest_{sport}_bets.parquet", index=False)
        if not simulated:                                                   # the weights a live scan is allowed to use
            MarketBlend().fit(P.stat, P.p_model, P.p_mkt, P.y, P.game_date).to_json(ROOT / "reports" / f"blend_{sport}.json")
    if cfg.verbose:
        print(render(res), flush=True)
    return res
