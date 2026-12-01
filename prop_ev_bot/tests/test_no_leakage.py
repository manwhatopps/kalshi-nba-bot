"""The feature pipeline must never see the game it is predicting, or any later game.

Method: build features, then rewrite one game's box score to 999 and build them again. Every feature on a row dated on
or before the rewritten game must be bit-for-bit identical; rows after it must change (otherwise the test proves nothing).
"""
import numpy as np
import pandas as pd
import pytest

from src.data.common import STATS
from src.data.nba_loader import synthetic_logs
from src.features.pipeline import add_upcoming, build_features, feature_columns

KEY = ["game_id", "player_id"]
BOX = ["minutes", "pts", "reb", "ast", "fg3m", "pra", "fga", "fta", "fg3a", "tov", "oreb", "team_score", "opp_score", "started"]


def frame(logs, availability=None):
    X = build_features(logs, "nba", availability)
    return X.sort_values(KEY).reset_index(drop=True)


@pytest.fixture(scope="module")
def logs():
    return synthetic_logs(n_players=60, n_games=50, seed=3)


def same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return a.shape == b.shape and all(np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True) for c in a.columns)


def test_future_stat_cannot_change_earlier_features(logs):
    base = frame(logs)
    cols = feature_columns(base, "nba")
    assert len(cols) > 60
    target = logs.sort_values("game_date").iloc[len(logs) // 2]
    hit = (logs.game_id == target.game_id) & (logs.player_id == target.player_id)
    assert hit.sum() == 1
    mutated = logs.copy()
    mutated.loc[hit, [c for c in BOX if c != "started"]] = 999.0
    after = frame(mutated)
    on_or_before = (base.game_date <= target.game_date).to_numpy()
    assert on_or_before.sum() > 100 and (~on_or_before).sum() > 100
    assert same(base.loc[on_or_before, cols], after.loc[on_or_before, cols]), "a feature dated on or before the game changed"
    later = ~on_or_before & (base.player_id == target.player_id).to_numpy()
    assert not same(base.loc[later, cols], after.loc[later, cols]), "later rows should react to the rewritten game"


def test_every_game_passes_the_same_check(logs):
    """Rewrite a whole date (all players, all games that day): nothing dated that day or earlier may move."""
    base = frame(logs)
    cols = feature_columns(base, "nba")
    day = sorted(logs.game_date.unique())[30]
    mutated = logs.copy()
    mutated.loc[mutated.game_date == day, [c for c in BOX if c != "started"]] = 999.0
    after = frame(mutated)
    keep = (base.game_date <= day).to_numpy()
    assert same(base.loc[keep, cols], after.loc[keep, cols])


def test_target_columns_are_not_features(logs):
    X = frame(logs)
    cols = set(feature_columns(X, "nba"))
    assert not cols & (set(STATS["nba"]) | set(BOX))
    assert {"pts_avg5", "pts_avg10", "pts_ewm", "minutes_avg10", "days_rest", "is_home", "opp_allowed_pts10", "dvp_pts10", "pace_exp"} <= cols


def test_first_game_has_no_history(logs):
    X = frame(logs)
    first = X[X.games_played == 0]
    assert len(first) and first.pts_avg5.isna().all() and first.minutes_avg10.isna().all()


def test_rolling_mean_matches_hand_calculation(logs):
    X = frame(logs)
    pid = X.player_id.value_counts().index[0]
    p = X[X.player_id == pid].sort_values("game_date")
    assert p.pts_avg5.iloc[7] == pytest.approx(p.pts.iloc[2:7].mean())
    assert p.pts_season.iloc[7] == pytest.approx(p.pts.iloc[:7].mean())


def test_availability_uses_only_prior_minutes(logs):
    day = sorted(logs.game_date.unique())[30]
    team = logs[logs.game_date == day].team.iloc[0]
    star = logs[(logs.team == team) & (logs.game_date < day)].groupby("name_key").minutes.mean().idxmax()
    av = pd.DataFrame({"game_date": [day], "name_key": [star], "status": ["out"]})
    X = frame(logs, av)
    row = X[(X.game_date == day) & (X.team == team)]
    assert (row.team_out_minutes > 5).all()
    assert (X[(X.game_date != day) | (X.team != team)].team_out_minutes == 0).all()
    mutated = logs.copy()
    mutated.loc[mutated.game_date >= day, "minutes"] = 999.0
    assert np.array_equal(frame(mutated, av).loc[(X.game_date == day).to_numpy(), "team_out_minutes"].to_numpy(),
                          X.loc[X.game_date == day, "team_out_minutes"].to_numpy())


def test_upcoming_rows_get_the_same_features(logs):
    last = logs.game_date.max()
    hist, final = logs[logs.game_date < last], logs[logs.game_date == last]
    g = final.drop_duplicates(["game_id", "team"])
    slate = pd.DataFrame({"game_id": g.game_id, "game_date": g.game_date, "team": g.team, "opponent": g.opponent, "home": g.home})
    up = frame(add_upcoming(hist, slate))
    full = frame(logs)
    cols = feature_columns(full, "nba")
    m = up[up.game_date == last].merge(full[full.game_date == last], on=KEY, suffixes=("_u", "_f"))
    assert len(m) > 10
    for c in ("pts_avg10", "minutes_ewm", "opp_allowed_pts10", "dvp_reb10", "days_rest", "pace_exp"):
        assert np.allclose(m[c + "_u"], m[c + "_f"], equal_nan=True), c
    assert set(cols) <= set(up.columns)
