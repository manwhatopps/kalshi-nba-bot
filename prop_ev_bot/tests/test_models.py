import numpy as np
import pandas as pd
import pytest
from scipy.stats import nbinom, norm, poisson

from src.data.nba_loader import synthetic_logs
from src.features.pipeline import build_features, feature_columns
from src.models import correlation as C
from src.models import prop_model as M

FAST = dict(n_estimators=40, n_jobs=1)


@pytest.fixture(scope="module")
def data():
    X = build_features(synthetic_logs(n_players=72, n_games=120, seed=5), "nba")
    return X, feature_columns(X, "nba")


def test_quantile_distribution_reproduces_its_own_quantiles():
    Q = np.array([[10.0, 14.0, 18.0, 23.0, 29.0]])
    for q, x in zip(M.QUANTILES, Q[0]):
        assert M.quantile_prob_ge(Q, x + 0.5)[0] == pytest.approx(1 - q, abs=1e-3)
    lines = np.arange(0, 60)
    p = np.array([M.quantile_prob_ge(Q, l)[0] for l in lines])
    assert (np.diff(p) <= 1e-12).all() and p[0] > 0.97 and p[-1] < 0.001


def test_quantile_crossing_is_repaired_and_normal_case_is_exact():
    assert M.quantile_prob_ge(np.array([[18.0, 14.0, 10.0, 29.0, 23.0]]), 20)[0] == pytest.approx(
        M.quantile_prob_ge(np.array([[10.0, 14.0, 18.0, 23.0, 29.0]]), 20)[0])
    mu, sd = 20.0, 6.0
    Q = (mu + sd * M.ZQ)[None, :]
    for line in (8, 15, 20, 27, 38):
        assert M.quantile_prob_ge(Q, line)[0] == pytest.approx(1 - norm.cdf((line - 0.5 - mu) / sd), abs=2e-3)


def test_count_distribution_matches_scipy():
    assert M.count_prob_ge(np.array([2.4]), 0.0, 3)[0] == pytest.approx(poisson.sf(2, 2.4))
    a, mu = 0.3, 5.0
    assert M.count_prob_ge(np.array([mu]), a, 7)[0] == pytest.approx(nbinom.sf(6, 1 / a, (1 / a) / (1 / a + mu)))
    assert M.count_prob_ge(np.array([mu]), a, 7)[0] > M.count_prob_ge(np.array([mu]), 0.0, 7)[0]      # fatter tail
    assert M.count_prob_ge(np.array([1.0]), 0.0, 1)[0] == pytest.approx(1 - np.exp(-1))


def test_scores():
    assert M.log_loss([0.5, 0.5], [1, 0]) == pytest.approx(np.log(2))
    assert M.brier([0.8, 0.2], [1, 0]) == pytest.approx(0.04)
    assert M.log_loss([1.0], [0]) < 20                                                              # clipped, never infinite


@pytest.mark.parametrize("stat", ["pts", "reb"])
def test_model_fits_calibrates_and_beats_the_base_rate(data, stat):
    X, cols = data
    d = M.trainable(X, "nba")
    days = np.sort(d.game_date.unique())
    cut = days[int(len(days) * 0.75)]
    m = M.PropModel("nba", stat, params=FAST).fit(d[d.game_date < cut], cols)
    test = d[d.game_date >= cut]
    assert m.iso is not None and m.report["n_cal"] >= 200
    line = M.LADDER[stat][2]
    raw, cal = m.prob_ge(test, line, calibrated=False), m.prob_ge(test, line)
    assert np.abs(cal - raw).max() <= M.CAL_CLAMP + 1e-9                                            # clamp holds
    assert ((cal > 0) & (cal < 1)).all()
    y = (test[stat] >= line).astype(float).to_numpy()
    base = np.full(len(y), (d[d.game_date < cut][stat] >= line).mean())
    assert M.log_loss(cal, y) < M.log_loss(base, y)
    lo, hi = m.prob_ge(test, M.LADDER[stat][0]), m.prob_ge(test, M.LADDER[stat][-1])
    assert (lo >= hi - 1e-9).all()                                                                  # more is never likelier
    centre, spread = m.centre_spread(test)
    assert (spread > 0).all() and np.corrcoef(centre, test[stat])[0, 1] > 0.15      # synthetic rebounds are mostly noise


def test_calibration_never_reads_the_test_period(data):
    X, cols = data
    d = M.trainable(X, "nba")
    days = np.sort(d.game_date.unique())
    cut = days[int(len(days) * 0.75)]
    a = M.PropModel("nba", "pts", params=FAST).fit(d[d.game_date < cut], cols)
    later = d.copy()
    later.loc[later.game_date >= cut, "pts"] = 999.0
    b = M.PropModel("nba", "pts", params=FAST).fit(later[later.game_date < cut], cols)
    t = d[d.game_date >= cut]
    assert np.array_equal(a.prob_ge(t, 20), b.prob_ge(t, 20))


def test_protected_gap():
    assert M.protected_gap(0.5, 0.04, 0.2) == pytest.approx(0.04 * 0.9)
    assert M.protected_gap(0.5, 0.0, 0.2) == 0


def test_copula_limits():
    p = [0.6, 0.5, 0.4]
    assert C.joint_prob(p, np.eye(3)) == pytest.approx(0.12, abs=2e-3)
    assert C.joint_prob(p, None) == pytest.approx(0.12)
    assert C.joint_prob([0.6, 0.4], np.array([[1, 0.999999], [0.999999, 1]])) == pytest.approx(0.4, abs=5e-3)
    assert C.joint_prob([0.6, 0.4], np.array([[1, -0.999999], [-0.999999, 1]])) == pytest.approx(0.0, abs=5e-3)
    assert C.joint_prob([0.37], None) == pytest.approx(0.37) and C.joint_prob([], None) == 1.0


@pytest.mark.parametrize("rho", [-0.6, -0.2, 0.3, 0.8])
def test_copula_matches_the_closed_form_for_two_medians(rho):
    R = np.array([[1, rho], [rho, 1]])
    assert C.joint_prob([0.5, 0.5], R) == pytest.approx(0.25 + np.arcsin(rho) / (2 * np.pi), abs=1e-3)


def test_copula_is_deterministic_and_rises_with_correlation():
    R = lambda r: np.array([[1, r, r], [r, 1, r], [r, r, 1]])
    assert C.joint_prob([0.5, 0.4, 0.3], R(0.3)) == C.joint_prob([0.5, 0.4, 0.3], R(0.3))
    a, b, c = (C.joint_prob([0.5, 0.4, 0.3], R(r)) for r in (0.0, 0.3, 0.6))
    assert a < b < c <= 0.3


def test_nearest_psd_repairs_an_impossible_matrix():
    bad = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])
    good = C.nearest_psd(bad)
    assert np.linalg.eigvalsh(good).min() > 0 and np.allclose(np.diag(good), 1) and np.allclose(good, good.T)


def test_measured_correlations_have_the_right_sign(data):
    X, _ = data
    cm = C.CorrelationModel("nba").fit(X)
    same = cm.table[("same", "*", "pts", "*", "pra")]
    assert same[0] > 0.5 and same[1] > 1000                                                         # points are part of PRA
    a = C.Leg("g1", "AAA", "1", "pts", "yes", prob=0.5)
    b = C.Leg("g1", "AAA", "1", "pra", "yes", prob=0.5)
    c = C.Leg("g2", "BBB", "9", "pts", "yes", prob=0.5)
    assert cm.rho(a, c) == 0.0
    assert cm.rho(a, C.Leg("g1", "AAA", "1", "pra", "no")) == pytest.approx(-cm.rho(a, b))
    assert cm.joint([a, b]) > 0.25 > cm.joint([a, C.Leg("g1", "AAA", "1", "pra", "no", prob=0.5)])
    assert cm.joint([a, c]) == pytest.approx(0.25, abs=1e-3)
    M3 = cm.matrix([a, b, c])
    assert M3.shape == (3, 3) and np.linalg.eigvalsh(M3).min() > 0
    assert len(cm.top(5)) == 5
