import numpy as np
import pandas as pd
import pytest

from src.backtest import walk_forward as W
from src.data.nba_loader import synthetic_logs
from src.features.pipeline import build_features, feature_columns
from src.models import prop_model as M
from src.strategy import ev_engine as E

CFG = W.Config(fold_days=40, min_train_days=60, params=dict(n_estimators=30, n_jobs=1), stats=["pts", "reb"], verbose=False)


@pytest.fixture(scope="module")
def run():
    X = build_features(synthetic_logs(n_players=72, n_games=150, seed=11), "nba")
    cols = feature_columns(X, "nba")
    H = W.simulated_market(M.trainable(X, "nba"), "nba")
    H = H[H.stat.isin(["pts", "reb"])]
    P, folds = W.predict(X, cols, H, "nba", CFG)
    B = W.trade(P, E.Limits(min_liquidity_usd=10), CFG, prob="p_model")
    return X, H, P, folds, B


def test_every_prediction_is_out_of_sample(run):
    X, H, P, folds, B = run
    assert len(folds) >= 2 and len(P) > 500
    for f in folds:
        assert f["train_rows"] > 0
    first = pd.Timestamp(folds[0]["start"])
    assert P.game_date.min() >= first
    assert X.game_date.min() + pd.Timedelta(days=CFG.min_train_days) <= first
    assert P.p_model.between(0, 1).all() and (np.abs(P.p_model - P.p_raw) <= M.CAL_CLAMP + 1e-9).all()


def test_future_results_do_not_change_past_predictions(run):
    X, H, P, folds, B = run
    cut = pd.Timestamp(folds[1]["start"])
    X2 = build_features(synthetic_logs(n_players=72, n_games=150, seed=11).pipe(
        lambda d: d.assign(pts=np.where(d.game_date >= cut, 999.0, d.pts))), "nba")
    P2, _ = W.predict(X2, feature_columns(X2, "nba"), H, "nba", CFG)
    a = P[P.game_date < cut].sort_values("ticker").p_model.to_numpy()
    b = P2[P2.game_date < cut].sort_values("ticker").p_model.to_numpy()
    assert len(a) > 100 and np.array_equal(a, b)


def test_bets_respect_fees_and_limits(run):
    X, H, P, folds, B = run
    assert len(B) > 0
    assert (B.ev_pct >= 3.0 - 1e-9).all()
    assert (B.p_model > B.break_even).all() and (B.break_even > B.price).all()       # the fee is inside the break-even
    assert (B.contracts >= 5).all()
    assert (B.stake <= 0.02 * B.bankroll_before + 1e-6).all()
    day = B.groupby("game_date").agg(stake=("stake", "sum"), bank=("bankroll_before", "first"))
    assert (day.stake <= 0.06 * day.bank + 1e-6).all()
    win = B[B.win == 1].iloc[0]
    assert win.pnl == pytest.approx(win.contracts * (1 - win.price) - win.fee)
    lose = B[B.win == 0].iloc[0]
    assert lose.pnl == pytest.approx(-(lose.contracts * lose.price + lose.fee))


def test_summary_and_report(run):
    X, H, P, folds, B = run
    r = W.summarise(P, B, E.Limits(), True, folds, "nba", B)
    assert r["simulated_market"] and r["overall"]["markets"] == len(P)
    assert r["bets_model_alone"]["n"] == len(B) and "*" in r["blend"]
    assert r["bets"]["n"] == len(B) and r["bets"]["pnl"] == pytest.approx(B.pnl.sum(), abs=0.01)
    assert r["bets"]["roi_pct"] == pytest.approx(B.pnl.sum() / B.stake.sum() * 100, abs=0.01)
    assert 0 <= r["bets"]["max_drawdown_pct"] <= 100
    text = W.render(r)
    assert "SIMULATED" in text and "log loss" in text and "fee-adjusted ROI" in text
    empty = W.summarise(P, B.iloc[:0], E.Limits(), True, folds, "nba")
    assert "none cleared" in W.render(empty)


def test_first_fold_has_no_earned_weight_so_it_follows_the_market(run):
    X, H, P, folds, B = run
    first = P[P.fold == 0]
    assert len(first) and (first.w_used == 0).all() and np.allclose(first.p_final, first.p_mkt)
    assert W.trade(first, E.Limits(min_liquidity_usd=10), CFG).empty                # the market price never clears its own fee
    later = P[P.fold > 0]
    assert (later.w_used >= 0).all() and later.p_final.between(0, 1).all()


def test_stale_crossed_prints_are_never_traded(run):
    X, H, P, folds, B = run
    row = P.iloc[[0]].assign(yes_cost=0.30, no_cost=0.50, p_mkt=0.40, p_final=0.40, p_model=0.40)   # YES + NO = 0.80: impossible book
    assert W.trade(row, E.Limits(min_liquidity_usd=10), CFG).empty
    honest = row.assign(no_cost=0.72, p_final=0.36, p_model=0.36)                                 # YES 0.30 + NO 0.72 = 1.02
    assert len(W.trade(honest, E.Limits(min_liquidity_usd=10), CFG)) == 1
