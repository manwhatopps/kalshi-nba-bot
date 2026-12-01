"""How much the model is allowed to move a price.

Kalshi's price already contains what the crowd knows (injury news, lineups, sharper models). A model that is worse than
the price on its own can still add a little information, or none. So the probability used for betting is

    logit(p) = logit(market) + w * (logit(model) - logit(market))

 * market = the mid price of the Kalshi market;
 * w is fitted on EARLIER out-of-sample markets only, per stat, by logistic regression in which the market's own
   (bias-corrected) price is the offset, so w measures only what the model adds;
 * the weight actually used is w minus three standard errors (clustered by day), floored at zero.
 * a bias in the market price itself (say, longshots a little overpriced) is measured but deliberately NOT traded here:
   the bot bets only where the model disagrees with the price and has earned the right to.

With w = 0 the bot's probability is the market's, nothing clears the fee, and it bets nothing. That is the correct
behaviour until the model has shown, on later data, that it knows something the price does not.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

Z = 3.0                    # the same three-standard-error bar the rest of the project uses before money moves
MIN_ROWS, MIN_DAYS = 2000, 25
HALF_SPREAD = 0.015        # a lone taker price sits about this far above the mid


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, float)))


def market_mid(yes_cost, no_cost):
    """Best estimate of the market's own probability from taker prices: the midpoint when both sides traded, otherwise
    the one price moved half a typical spread toward the middle."""
    y, n = np.asarray(yes_cost, float), np.asarray(no_cost, float)
    both = (y + 1 - n) / 2
    return np.clip(np.where(~np.isnan(y) & ~np.isnan(n), both, np.where(~np.isnan(y), y - HALF_SPREAD, 1 - n + HALF_SPREAD)), 0.005, 0.995)


def _irls(X: np.ndarray, y: np.ndarray, offset: np.ndarray, iters: int = 50) -> np.ndarray:
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sigmoid(offset + X @ b)
        W = np.clip(p * (1 - p), 1e-9, None)
        step = np.linalg.solve((X * W[:, None]).T @ X + 1e-9 * np.eye(X.shape[1]), X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return b


@dataclass
class Weight:
    a: float = 0.0
    b: float = 1.0
    w: float = 0.0          # fitted
    se: float = float("inf")
    used: float = 0.0       # max(0, w - Z * se): what the bot applies
    n: int = 0
    days: int = 0


@dataclass
class MarketBlend:
    weights: dict = field(default_factory=dict)      # stat -> Weight, plus "*" for all stats pooled

    @staticmethod
    def _fit_one(p_model, p_mkt, y, day) -> Weight:
        y = np.asarray(y, float)
        lm = logit(p_mkt)
        n, days = len(y), len(np.unique(day))
        if n < MIN_ROWS or days < MIN_DAYS:
            return Weight(n=n, days=days)
        a, b = _irls(np.column_stack([np.ones(n), lm]), y, np.zeros(n))
        off = a + b * lm
        d = logit(p_model) - off
        w = float(_irls(d[:, None], y, off)[0])
        p = sigmoid(off + w * d)
        H = float((p * (1 - p) * d * d).sum())
        _, inv = np.unique(day, return_inverse=True)
        score = np.bincount(inv, weights=(y - p) * d)
        se = float(np.sqrt((score ** 2).sum()) / H) if H > 0 else float("inf")
        return Weight(float(a), float(b), w, se, float(max(0.0, w - Z * se)), n, days)

    def fit(self, stat, p_model, p_mkt, y, day) -> "MarketBlend":
        stat, p_model, p_mkt, y, day = (np.asarray(v) for v in (stat, p_model, p_mkt, y, day))
        self.weights = {"*": self._fit_one(p_model, p_mkt, y, day)}
        for s in np.unique(stat):
            k = stat == s
            self.weights[str(s)] = self._fit_one(p_model[k], p_mkt[k], y[k], day[k])
        return self

    def weight(self, stat: str) -> Weight:
        """The stat's own weight when it has enough history; never more than it has earned."""
        w = self.weights.get(stat)
        return w if w is not None and w.n >= MIN_ROWS else Weight()

    def apply(self, stat, p_model, p_mkt) -> np.ndarray:
        stat = np.broadcast_to(np.asarray(stat, dtype=object), np.shape(p_model))
        p_model, p_mkt = np.asarray(p_model, float), np.asarray(p_mkt, float)
        out = np.empty(len(p_model))
        for s in np.unique(stat):
            k = stat == s
            w = self.weight(str(s))
            off = logit(p_mkt[k])
            out[k] = sigmoid(off + w.used * (logit(p_model[k]) - off))
        return out

    def earned(self) -> bool:
        return any(w.used > 0 for k, w in self.weights.items() if k != "*")

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({k: vars(v) for k, v in self.weights.items()}, indent=1))

    @classmethod
    def from_json(cls, path: Path) -> "MarketBlend":
        if not Path(path).exists():
            return cls()
        return cls({k: Weight(**v) for k, v in json.loads(Path(path).read_text()).items()})
