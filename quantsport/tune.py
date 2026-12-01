"""The tuning bench: an automated search over each model's settings with a champion that is hard to dethrone.

`python -m quantsport tune --sport nfl|nba --trials 40` runs an Optuna search (a Bayesian optimiser, so it needs far
fewer tries than a grid). Every trial is a full walk-forward run scored by margin miss on the TUNING seasons only. The
best trial is then scored once on the CHECK seasons, which the search never saw. It replaces the current settings (the
champion) only if it is better by `MARGIN` points on both. Whatever happens is appended to data/model_registry.json, so
there is a record of every challenger and why it was or was not promoted.

The guard matters more than the optimiser: with a few hundred games per half, differences under about 0.05 points are
noise, and a search that is allowed to keep small wins will fit the check seasons by accident over many reruns.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from bot import config as botcfg

REGISTRY = botcfg.DATA_DIR / "model_registry.json"
OVERRIDES = botcfg.DATA_DIR / "model_params.json"
MARGIN = 0.03          # points of margin miss a challenger must gain on BOTH halves

SPACE = {
    "nfl": dict(half_life=(60.0, 300.0), ridge=(50.0, 600.0), ridge_def=(1.0, 5.0), qb_half_life=(200.0, 1500.0), qb_n0=(100.0, 1000.0), qb_prior=(-0.12, 0.0)),
    "nba": dict(half_life=(30.0, 200.0), ridge=(2.0, 20.0), p_half=(60.0, 600.0), n0=(50.0, 1500.0)),
}
SPLIT = {"nfl": ((2023, 2024), (2025, 2026)), "nba": (("2025-26",), ("2026-27",))}


def overrides(sport: str) -> dict:
    """Promoted settings for a model, if any (read by the models at import)."""
    try:
        return json.loads(OVERRIDES.read_text()).get(sport, {}) if OVERRIDES.exists() else {}
    except Exception:
        return {}


def _model(sport: str):
    from .models import nba_eff, nfl_eff
    return nfl_eff if sport == "nfl" else nba_eff


def scores(sport: str, par: dict, data) -> dict:
    d = _model(sport).walk(par, data).dropna(subset=["mu"])
    tune, check = SPLIT[sport]
    out = {}
    for name, seasons in (("tune", tune), ("check", check)):
        x = d[d.season.isin(list(seasons))]
        out[name] = float((x.mu - x.margin).abs().mean())
        out[name + "_n"] = int(len(x))
    return out


def run(sport: str, trials: int = 40, seed: int = 7, verbose: bool = True) -> dict:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    mod = _model(sport)
    data = mod.load()
    champion = scores(sport, mod.PARAMS, data)

    def objective(trial):
        par = dict(mod.PARAMS) | {k: trial.suggest_float(k, lo, hi) for k, (lo, hi) in SPACE[sport].items()}
        return scores(sport, par, data)["tune"]

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial({k: float(np.clip(mod.PARAMS[k], lo, hi)) for k, (lo, hi) in SPACE[sport].items()})      # the champion goes first
    study.optimize(objective, n_trials=trials)
    best = {k: round(float(v), 4) for k, v in study.best_params.items()}
    challenger = scores(sport, dict(mod.PARAMS) | best, data)
    gain_t, gain_c = champion["tune"] - challenger["tune"], champion["check"] - challenger["check"]
    promote = bool(gain_t >= MARGIN and gain_c >= MARGIN)
    entry = dict(when=pd.Timestamp.now(tz="UTC").isoformat(timespec="minutes"), sport=sport, trials=trials, champion=champion, challenger=challenger,
                 challenger_params=best, gain_tune=round(gain_t, 4), gain_check=round(gain_c, 4), promoted=promote, rule=f"needs {MARGIN} points on both halves")
    reg = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else []
    reg.append(entry)
    REGISTRY.write_text(json.dumps(reg, indent=1))
    if promote:
        cur = json.loads(OVERRIDES.read_text()) if OVERRIDES.exists() else {}
        cur[sport] = best
        OVERRIDES.write_text(json.dumps(cur, indent=1))
    if verbose:
        print(f"\nTUNING BENCH, {sport.upper()}: {trials} walk-forward trials, searched on the tuning seasons only.")
        print(f"  champion (current settings): tuning seasons {champion['tune']:.3f} ({champion['tune_n']} games), check seasons {champion['check']:.3f} ({champion['check_n']})")
        print(f"  best challenger:             tuning seasons {challenger['tune']:.3f}, check seasons {challenger['check']:.3f}   {best}")
        print(f"  gain: {gain_t:+.3f} on the tuning seasons, {gain_c:+.3f} on the check seasons (needs {MARGIN} on both) -> "
              + ("PROMOTED: these settings are now live." if promote else "not promoted: the champion stays."))
    return entry
