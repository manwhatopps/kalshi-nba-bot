import numpy as np
import pytest

from src.models.blend import MarketBlend, Weight, logit, market_mid, sigmoid


def world(n=40000, info=0.0, seed=0):
    """A market that is right on average, and a model that either knows something extra (`info`) or is pure noise."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1.0, n)
    extra = rng.normal(0, 0.6, n)
    truth = sigmoid(base + info * extra)
    y = (rng.random(n) < truth).astype(float)
    p_mkt = sigmoid(base)
    p_model = sigmoid(base + extra)                       # sees `extra`; only useful when info > 0
    day = rng.integers(0, 200, n)
    return np.array(["pts"] * n), p_model, p_mkt, y, day


def test_a_model_with_no_information_earns_no_weight():
    stat, pm, pk, y, day = world(info=0.0)
    b = MarketBlend().fit(stat, pm, pk, y, day)
    w = b.weight("pts")
    assert abs(w.w) < 0.1 and w.used == 0.0 and not b.earned()
    assert np.allclose(b.apply(stat[:500], pm[:500], pk[:500]), pk[:500], atol=1e-4)        # exactly the market's price


def test_a_model_with_real_information_earns_a_conservative_weight():
    stat, pm, pk, y, day = world(info=1.0)
    b = MarketBlend().fit(stat, pm, pk, y, day)
    w = b.weight("pts")
    assert 0.8 < w.w < 1.2 and 0 < w.used < w.w and b.earned()
    assert w.used == pytest.approx(w.w - 3 * w.se)
    out = b.apply(stat[:2000], pm[:2000], pk[:2000])
    assert np.all((out - pk[:2000]) * (pm[:2000] - pk[:2000]) >= -1e-12)                   # moves toward the model, never past it
    assert np.all(np.abs(out - pk[:2000]) <= np.abs(pm[:2000] - pk[:2000]) + 1e-12)


def test_too_little_history_means_zero_weight():
    stat, pm, pk, y, day = world(n=500, info=1.0)
    b = MarketBlend().fit(stat, pm, pk, y, day)
    assert b.weight("pts").used == 0 and b.weight("never seen").used == 0
    assert np.allclose(b.apply(stat, pm, pk), pk, atol=1e-4)


def test_market_mid():
    m = market_mid([0.52, 0.52, np.nan], [0.50, np.nan, 0.50])
    assert m[0] == pytest.approx(0.51) and m[1] == pytest.approx(0.505) and m[2] == pytest.approx(0.515)


def test_round_trip(tmp_path):
    b = MarketBlend({"pts": Weight(0.1, 0.9, 0.3, 0.05, 0.2, 5000, 60)})
    b.to_json(tmp_path / "b.json")
    assert MarketBlend.from_json(tmp_path / "b.json").weight("pts").used == 0.2
    assert MarketBlend.from_json(tmp_path / "missing.json").weights == {}
