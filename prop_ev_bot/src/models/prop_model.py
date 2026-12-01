"""Distribution models for player stats.

A prop is a price on P(stat >= line), and Kalshi lists many lines per player, so the model predicts the whole
distribution and reads any line off it:

 * "quantile" stats (points, PRA, yards): five LightGBM quantile regressions (10/25/50/75/90). The five points are joined
   into a smooth distribution in normal-score space (piecewise linear, tails continued with the outer slopes), which keeps
   the skew the quantiles show.
 * "count" stats (rebounds, assists, threes, receptions, touchdowns): a LightGBM Poisson-mean model plus a measured
   over-dispersion, priced with a negative binomial. Quantile regression is unstable on small integers.

Raw probabilities are then calibrated with isotonic regression fitted on a later, untouched slice of the training window,
and the correction is clamped to +/- 0.15. Model quality is judged on log loss and Brier score, never on win/loss accuracy.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import nbinom, norm, poisson
from sklearn.isotonic import IsotonicRegression

from ..data.common import STATS

QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
ZQ = norm.ppf(QUANTILES)
CAL_CLAMP = 0.15
MAX_EXIT_RATE = 0.02
LGB = dict(n_estimators=220, learning_rate=0.05, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=4, random_state=0)
# the lines Kalshi usually lists; used to build calibration examples and the simulated market
LADDER = {"pts": [10, 15, 20, 25, 30, 35, 40], "reb": [2, 4, 6, 8, 10, 12, 14], "ast": [2, 4, 6, 8, 10, 12], "fg3m": [1, 2, 3, 4, 5, 6],
          "pra": [15, 20, 25, 30, 35, 40, 45, 50], "pass_yds": [175, 200, 225, 250, 275, 300], "rush_yds": [20, 30, 40, 50, 60, 70, 80, 100],
          "rec_yds": [10, 20, 30, 40, 50, 60, 70, 80, 100], "rec": [2, 3, 4, 5, 6, 7, 8], "td": [1, 2]}


def log_loss(p, y) -> float:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier(p, y) -> float:
    return float(((np.asarray(p, float) - np.asarray(y, float)) ** 2).mean())


def quantile_prob_ge(Q: np.ndarray, line) -> np.ndarray:
    """P(X >= line) for integer-valued X from each row's predicted quantiles (columns in QUANTILES order).
    X >= line is treated as X > line - 0.5 on a continuous scale."""
    Q = np.sort(np.asarray(Q, float), axis=1)
    span = np.maximum(Q[:, -1] - Q[:, 0], 1e-6)
    Q = Q + np.arange(Q.shape[1]) * 1e-4 * span[:, None]                  # strictly increasing knots
    t = np.broadcast_to(np.asarray(line, float) - 0.5, (len(Q),)).astype(float)
    slope = (ZQ[1:] - ZQ[:-1]) / (Q[:, 1:] - Q[:, :-1])                   # dz/dx per segment
    k = np.clip((t[:, None] >= Q[:, 1:-1]).sum(axis=1), 0, Q.shape[1] - 2)  # segment index, tails use the outer segments
    rows = np.arange(len(Q))
    z = ZQ[k] + slope[rows, k] * (t - Q[rows, k])
    return 1 - norm.cdf(z)


def count_prob_ge(mu: np.ndarray, alpha: float, line) -> np.ndarray:
    """P(X >= line) for a count with mean mu and variance mu + alpha * mu^2 (negative binomial; Poisson when alpha ~ 0)."""
    mu = np.clip(np.asarray(mu, float), 1e-6, None)
    k = np.broadcast_to(np.ceil(np.asarray(line, float)) - 1, mu.shape)
    if alpha < 1e-6:
        return poisson.sf(k, mu)
    n = 1.0 / alpha
    return nbinom.sf(k, n, n / (n + mu))


def protected_gap(p_yes: np.ndarray | float, exit_rate: float, exit_hit_ratio: float):
    """Probability that a PROTECTED contract is refunded at the pre-game price instead of losing: the player leaves
    in the first half and has not reached the line. Used by the EV engine; a standard contract has no such refund."""
    return exit_rate * (1 - np.clip(exit_hit_ratio * np.asarray(p_yes, float), 0, 1))


@dataclass
class PropModel:
    sport: str
    stat: str
    params: dict = field(default_factory=dict)
    kind: str = ""
    cols: list = field(default_factory=list)
    models: list = field(default_factory=list)
    alpha: float = 0.0
    iso: IsotonicRegression | None = None
    exit_rate: float = 0.0
    exit_hit_ratio: float = 0.0
    report: dict = field(default_factory=dict)

    def __post_init__(self):
        self.kind = self.kind or STATS[self.sport][self.stat]

    # ---- fitting -------------------------------------------------------------------------------------------------
    def _fit_base(self, X: pd.DataFrame, y: np.ndarray) -> None:
        import lightgbm as lgb
        p = {**LGB, **self.params}
        if self.kind == "quantile":
            self.models = [lgb.LGBMRegressor(objective="quantile", alpha=q, **p).fit(X, y) for q in QUANTILES]
        else:
            m = lgb.LGBMRegressor(objective="poisson", **p).fit(X, y)
            mu = np.clip(m.predict(X), 1e-6, None)
            self.models = [m]
            self.alpha = float(max(0.0, ((y - mu) ** 2 - mu).mean() / (mu ** 2).mean()))

    def fit(self, train: pd.DataFrame, cols: list[str], calib_frac: float = 0.2) -> "PropModel":
        """`train` must be in date order already filtered to rows with a known result. The base model is fitted on the
        earlier part and the calibration on the last `calib_frac` of dates, so calibration is out of sample."""
        self.cols = list(cols)
        train = train.sort_values("game_date", kind="stable")
        days = np.sort(train.game_date.unique())
        cut = days[int(len(days) * (1 - calib_frac))] if calib_frac > 0 and len(days) > 10 else None
        base = train if cut is None else train[train.game_date < cut]
        self._fit_base(base[self.cols], base[self.stat].to_numpy(float))
        self.report = dict(n_fit=int(len(base)), n_cal=0)
        if cut is not None:
            cal = train[train.game_date >= cut]
            p, y, ex = self._ladder(cal)
            keep = (p > 0.02) & (p < 0.98)
            if keep.sum() >= 200:
                self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p[keep], y[keep])
                pc = self._calibrate(p[keep])
                self.report.update(n_cal=int(keep.sum()), cal_logloss_raw=log_loss(p[keep], y[keep]), cal_logloss=log_loss(pc, y[keep]),
                                   cal_brier_raw=brier(p[keep], y[keep]), cal_brier=brier(pc, y[keep]))
            if ex.any():                                                  # how often an early exit happens, and how it hits
                # Box scores cannot tell "left at half-time and did not return" from foul trouble or a blowout, so the
                # measured share of short games overstates it. It is capped until play-by-play is used to measure it.
                self.exit_rate = float(min(ex.mean(), MAX_EXIT_RATE))
                self.exit_hit_ratio = float(y[ex].mean() / max(p[ex].mean(), 1e-6))
        return self

    def _ladder(self, d: pd.DataFrame):
        """(raw probability, outcome, early-exit flag) for every row of `d` at every usual line."""
        ps, ys, es = [], [], []
        y = d[self.stat].to_numpy(float)
        usual = d.minutes_avg10.to_numpy(float)
        early = (d.minutes.to_numpy(float) < 0.5 * usual) & (usual >= (15 if self.sport == "nba" else 4))
        dist = self.distribution(d)
        for line in LADDER[self.stat]:
            ps.append(self._raw(dist, line)); ys.append((y >= line).astype(float)); es.append(early)
        return np.concatenate(ps), np.concatenate(ys), np.concatenate(es)

    # ---- prediction ----------------------------------------------------------------------------------------------
    def distribution(self, X: pd.DataFrame) -> np.ndarray:
        """Quantile stats: an (n, 5) array of quantiles. Count stats: an (n,) array of means."""
        F = X[self.cols]
        if self.kind == "quantile":
            return np.column_stack([m.predict(F) for m in self.models])
        return np.clip(self.models[0].predict(F), 1e-6, None)

    def _raw(self, dist: np.ndarray, line) -> np.ndarray:
        return quantile_prob_ge(dist, line) if self.kind == "quantile" else count_prob_ge(dist, self.alpha, line)

    def _calibrate(self, p: np.ndarray) -> np.ndarray:
        if self.iso is None:
            return p
        return np.clip(np.clip(self.iso.predict(p), p - CAL_CLAMP, p + CAL_CLAMP), 1e-4, 1 - 1e-4)

    def prob_ge(self, X: pd.DataFrame, line, calibrated: bool = True, dist: np.ndarray | None = None) -> np.ndarray:
        """P(stat >= line) per row; `line` is a number or one value per row."""
        dist = self.distribution(X) if dist is None else dist
        p = np.clip(self._raw(dist, line), 1e-4, 1 - 1e-4)
        return self._calibrate(p) if calibrated else p

    def centre_spread(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """A typical value and a standard deviation per row (for the book benchmark and for sanity checks)."""
        d = self.distribution(X)
        if self.kind == "quantile":
            d = np.sort(d, axis=1)
            return d[:, 2], np.maximum((d[:, 4] - d[:, 0]) / (ZQ[4] - ZQ[0]), 1e-6)
        return d, np.sqrt(d + self.alpha * d ** 2)


NFL_ROLE = {"pass_yds": (("pass_att_avg10",), 10.0), "rush_yds": (("carries_avg10",), 3.0), "rec_yds": (("targets_avg10",), 2.0),
            "rec": (("targets_avg10",), 2.0), "td": (("carries_avg10", "targets_avg10"), 3.0)}


def relevant(d: pd.DataFrame, sport: str, stat: str) -> pd.Series:
    """The players a stat's markets are actually written on: rotation players in the NBA; in the NFL, players with the
    role for that stat (passers for passing yards, and so on). Each model learns and is calibrated on that group."""
    if sport == "nba":
        return d.minutes_avg10 >= 15
    cols, floor = NFL_ROLE[stat]
    return sum(d[c].fillna(0) for c in cols) >= floor


def fit_all(train: pd.DataFrame, cols: list[str], sport: str, stats=None, params: dict | None = None, calib_frac: float = 0.2) -> dict[str, PropModel]:
    out = {}
    for s in (stats or STATS[sport]):
        t = train[train[s].notna() & relevant(train, sport, s)]
        if len(t) >= 500:
            out[s] = PropModel(sport, s, params=params or {}).fit(t, cols, calib_frac)
    return out


def trainable(X: pd.DataFrame, sport: str) -> pd.DataFrame:
    """Rows a model may learn from: a played game by someone with enough history for the features to mean something."""
    floor = 8.0 if sport == "nba" else 2.0
    return X[(X.games_played >= 5) & (X.minutes_avg10 >= floor) & X.minutes.notna()]
