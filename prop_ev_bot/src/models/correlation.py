"""Leg correlation and joint probability for combos.

Multiplying leg probabilities assumes legs are independent. Same-game legs are not: a quarterback's passing yards and his
receiver's receiving yards rise together; two teammates share one ball. This module

 1. measures those correlations from history. Each player-game stat is turned into a surprise (how far it landed from
    the player's own prior average, in units of his prior spread), and surprises are correlated across pairs in the
    same game, grouped by relationship: same player, teammates, opponents (and by position for the NFL);
 2. prices a combo with a Gaussian copula: P(all legs hit) = Phi_n(Phi^-1(p_1), ..., Phi^-1(p_n); R).

The copula keeps every leg's own probability exactly and only changes how they combine.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm, qmc

from ..data.common import STATS

SHRINK_N = 300.0          # a measured correlation is pulled toward zero as if 300 independent pairs said "none"
SAME_LINE_RHO = 0.97      # two lines on the same player and stat (Kalshi normally refuses these in one combo anyway)


@dataclass
class Leg:
    game_id: str
    team: str
    player_id: str
    stat: str
    side: str = "yes"            # "yes" = at least the line, "no" = under it
    position: str = "*"
    prob: float = 0.5
    ticker: str = ""
    event_ticker: str = ""
    price: float | None = None   # what this leg costs on its own, for reference
    label: str = ""


def surprises(X: pd.DataFrame, sport: str) -> pd.DataFrame:
    """Standardised surprise per player-game and stat, from features that only know the past."""
    out = X[["game_id", "team", "player_id", "position"]].copy()
    ok = (X.games_played >= 5) & X.minutes.notna()
    for s in STATS[sport]:
        sd = X[f"{s}_std10"].clip(lower=max(0.5, float(X[s].std()) * 0.25))
        out[s] = ((X[s] - X[f"{s}_avg10"]) / sd).where(ok).clip(-3, 3)
    return out


def nearest_psd(C: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Closest valid correlation matrix: clip negative eigenvalues, then rescale the diagonal back to 1."""
    C = (C + C.T) / 2
    w, v = np.linalg.eigh(C)
    C = (v * np.clip(w, eps, None)) @ v.T
    d = np.sqrt(np.diag(C))
    C = C / np.outer(d, d)
    np.fill_diagonal(C, 1.0)
    return C


def joint_prob(probs, corr: np.ndarray | None = None, n_points: int = 8192, seed: int = 7) -> float:
    """P(every leg hits) under a Gaussian copula. Deterministic: Genz's method on a fixed Sobol sequence."""
    p = np.clip(np.asarray(probs, float), 1e-9, 1 - 1e-9)
    n = len(p)
    if n == 0:
        return 1.0
    if n == 1 or corr is None:
        return float(np.prod(p))
    R = nearest_psd(np.asarray(corr, float))
    R = (1 - 1e-7) * R + 1e-7 * np.eye(n)
    L = np.linalg.cholesky(R)
    b = norm.ppf(p)
    w = qmc.Sobol(d=n - 1, scramble=True, seed=seed).random(n_points)
    w = np.clip(w, 1e-12, 1 - 1e-12)
    e = np.full(n_points, norm.cdf(b[0] / L[0, 0]))
    f = e.copy()
    y = np.zeros((n_points, n - 1))
    for i in range(1, n):
        y[:, i - 1] = norm.ppf(np.clip(w[:, i - 1] * e, 1e-300, 1 - 1e-16))
        e = norm.cdf((b[i] - y[:, :i] @ L[i, :i]) / L[i, i])
        f *= e
    return float(np.clip(f.mean(), 0.0, float(p.min())))


@dataclass
class CorrelationModel:
    sport: str
    table: dict = field(default_factory=dict)      # (relation, posA, statA, posB, statB) -> (rho, n)
    by_position: bool = False
    positions: dict = field(default_factory=dict)  # name key -> position, so legs built from market names can be placed

    def fit(self, X: pd.DataFrame) -> "CorrelationModel":
        self.by_position = self.sport == "nfl"
        stats = list(STATS[self.sport])
        Z = surprises(X, self.sport)
        Z["pos"] = Z.position if self.by_position else "*"
        if "name_key" in X:
            last = X.sort_values("game_date").drop_duplicates("name_key", keep="last")
            self.positions = dict(zip(last.name_key, last.position))
        # A proper correlation per pair type: sum(xy) / sqrt(sum(x^2) * sum(y^2)) over the pairs of that type, so each
        # stat is scaled by its spread among the players it is paired for (a quarterback's passing yards are scaled
        # among quarterbacks, not among receivers who never pass).
        acc = defaultdict(lambda: np.zeros(4))                               # key -> [sum xy, sum x^2, sum y^2, pairs]

        def add(rel, pa, a, pb, b, sxy, sxx, syy, n):
            if n > 0:
                acc[(rel, pa, a, pb, b)] += (sxy, sxx, syy, n)

        for _, g in Z.groupby("game_id", sort=False):
            teams = {}
            for (team, pos), t in g.groupby(["team", "pos"], sort=False):
                v = t[stats].to_numpy(float)
                m = (~np.isnan(v)).astype(float)
                v0 = np.where(m > 0, v, 0.0)
                teams.setdefault(team, {})[pos] = (v0.sum(0), m.sum(0), v0.T @ v0, m.T @ m, (v0 ** 2).T @ m, (v0 ** 2).sum(0))
            names = list(teams)
            for team in names:
                for pa, (sa, na, xa, ca, qa, q2a) in teams[team].items():
                    for i, a in enumerate(stats):
                        for j, b in enumerate(stats):
                            if i != j:
                                add("same", pa, a, pa, b, xa[i, j], qa[i, j], qa[j, i], ca[i, j])
                            add("team", pa, a, pa, b, sa[i] * sa[j] - xa[i, j], q2a[i] * na[j] - qa[i, j], na[i] * q2a[j] - qa[j, i],
                                na[i] * na[j] - ca[i, j])
                            for pb, (sb, nb, _, _, _, q2b) in teams[team].items():
                                if pb != pa:
                                    add("team", pa, a, pb, b, sa[i] * sb[j], q2a[i] * nb[j], na[i] * q2b[j], na[i] * nb[j])
                            for other in names:
                                if other != team:
                                    for pb, (sb, nb, _, _, _, q2b) in teams[other].items():
                                        add("opp", pa, a, pb, b, sa[i] * sb[j], q2a[i] * nb[j], na[i] * q2b[j], na[i] * nb[j])
        self.table = {}
        for k, (sxy, sxx, syy, n) in acc.items():
            if sxx > 1e-9 and syy > 1e-9 and n >= 30:
                r = float(np.clip(sxy / np.sqrt(sxx * syy), -1, 1))
                self.table[k] = (r * n / (n + SHRINK_N), int(n))
        return self

    def rho(self, a: Leg, b: Leg) -> float:
        if a.game_id != b.game_id:
            return 0.0
        if a.player_id == b.player_id:
            r = SAME_LINE_RHO if a.stat == b.stat else self._get("same", a, b)
        else:
            r = self._get("team" if a.team == b.team else "opp", a, b)
        return r * (1 if a.side == b.side else -1)

    def _get(self, rel: str, a: Leg, b: Leg) -> float:
        pa, pb = (a.position, b.position) if self.by_position else ("*", "*")
        for key in ((rel, pa, a.stat, pb, b.stat), (rel, pb, b.stat, pa, a.stat)):
            if key in self.table:
                return self.table[key][0]
        return 0.0

    def matrix(self, legs: list[Leg]) -> np.ndarray:
        n = len(legs)
        C = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                C[i, j] = C[j, i] = float(np.clip(self.rho(legs[i], legs[j]), -0.99, 0.99))
        return nearest_psd(C) if n > 1 else C

    def joint(self, legs: list[Leg]) -> float:
        return joint_prob([l.prob for l in legs], self.matrix(legs))

    def top(self, n: int = 12) -> pd.DataFrame:
        r = [dict(relation=k[0], a=f"{k[1]} {k[2]}".strip("* "), b=f"{k[3]} {k[4]}".strip("* "), rho=v[0], pairs=v[1]) for k, v in self.table.items()]
        d = pd.DataFrame(r)
        return d.reindex(d.rho.abs().sort_values(ascending=False).index).head(n) if len(d) else d

    def to_json(self, path) -> None:
        import json
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(dict(sport=self.sport, by_position=self.by_position, positions=self.positions,
                                              table=[[*k, round(v[0], 5), v[1]] for k, v in self.table.items()])))

    @classmethod
    def from_json(cls, path) -> "CorrelationModel | None":
        import json
        from pathlib import Path
        if not Path(path).exists():
            return None
        d = json.loads(Path(path).read_text())
        return cls(d["sport"], {tuple(r[:5]): (r[5], r[6]) for r in d["table"]}, d["by_position"], d.get("positions", {}))
