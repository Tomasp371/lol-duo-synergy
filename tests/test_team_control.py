"""Tests for team strength as a separate, outcome-only diagnostic."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from src.forecast.games import SLOTS, group_series
from src.forecast.replay import evaluate
from team_control import evaluate_control, rating, report, update, weekly_features

TEST = pd.Timestamp("2025-02-01", tz="UTC")
DAY = pd.Timedelta(days=1)
DEV = TEST - 21 * DAY


def history():
    rows = []
    for i, day in enumerate([-31, -26, -21, -15, -9, -5, -1, 0, 6, 7, 11, 15]):
        rows.append(
            {
                "gameid": str(day),
                "date": TEST + day * DAY,
                "league": "L",
                "patch": "15.1",
                "blue_team": "B" if day == 7 else "A",
                "red_team": "C" if day == -1 else "A" if day == 7 else "B",
                "blue_win": i % 2,
                **{slot: str((i + j) % 13) for j, slot in enumerate(SLOTS)},
            }
        )
    return group_series(pd.DataFrame(rows))


def test_completion_day_is_batched_and_ratings_decay():
    games = history().iloc[:3].copy()
    games["end"] = TEST
    book = {}
    update(book, games)
    # Team A lost twice and won once. All three games used neutral ratings.
    assert rating(book, "a", 2025) == -10
    assert rating(book, "B", 2026) == 5
    assert rating(book, "A", 2027) == -2.5
    assert rating(book, "unknown", 2027) == 0


def test_weekly_control_matches_original_m2_and_freezes_across_side_swaps():
    games = history()
    pred, manifest = evaluate_control(games, DEV, TEST)
    original = evaluate(games, TEST, {"m1_c": 0.01, "m2_c": 0.01, "half_life": 8})
    assert pred.gameid.tolist() == original.gameid.tolist()
    np.testing.assert_allclose(pred.M2, original.M2)
    assert manifest["development_games"] == 4
    assert (pred.last_training_day < pred.cutoff - DAY).all()
    pair = pred[pred.gameid.isin(["6", "7"])]
    assert pair.series.nunique() == 1 and pair.cutoff.nunique() == 1
    assert pair.elo_gap.iloc[0] != 0
    assert pair.elo_gap.sum() == pytest.approx(0)
    assert (
        ((pred[["team", "team_picks"]] > 0) & (pred[["team", "team_picks"]] < 1))
        .all()
        .all()
    )


def test_future_and_embargoed_labels_cannot_change_frozen_fit_or_first_week():
    games = history()
    pred, fit = evaluate_control(games, DEV, TEST)
    later = games.date >= TEST - DAY
    games.loc[later, "blue_win"] = 1 - games.loc[later, "blue_win"]
    changed, new_fit = evaluate_control(games, DEV, TEST)
    assert new_fit == fit
    cols = ["elo_gap", "pick_logit", "M2", "team", "team_picks"]
    pd.testing.assert_frame_equal(
        pred.loc[pred.cutoff == TEST, cols], changed.loc[changed.cutoff == TEST, cols]
    )
    assert pred.elo_gap.iloc[-1] != changed.elo_gap.iloc[-1]


def test_extended_replay_alignment_and_nested_comparison(tmp_path):
    games = history()
    dev = weekly_features(games[games.end < TEST - DAY], DEV, TEST)
    pred = weekly_features(games, TEST, games.start.max() + DAY)
    for frame, name in [(dev, "development.csv"), (pred, "predictions.csv")]:
        frame["M5"] = expit(logit(frame.M2) + frame.index * 0.01)
        frame.iloc[::-1].to_csv(tmp_path / name, index=False)
    controlled, fit = evaluate_control(games, DEV, TEST, tmp_path)
    np.testing.assert_allclose(
        controlled.interaction_logit, pred.index * 0.01, atol=1e-10
    )
    report(controlled, fit, tmp_path / "results")
    pairs = pd.read_csv(tmp_path / "results/comparisons.csv")
    assert set(pairs[pairs.baseline == "team_picks"].candidate) == {"team_interactions"}
    assert set(pairs.unit) == {"cutoff", "series"}
    pred["cutoff"] += DAY
    pred.to_csv(tmp_path / "predictions.csv", index=False)
    with pytest.raises(ValueError, match="mismatched forecasts"):
        evaluate_control(games, DEV, TEST, tmp_path)


def test_pick_feature_excludes_side_and_team_advantage():
    games = history()
    first = games.gameid == "0"
    before = weekly_features(games, TEST, TEST + DAY)
    games.loc[first, SLOTS] = games.loc[first, SLOTS[5:] + SLOTS[:5]].to_numpy()
    after = weekly_features(games, TEST, TEST + DAY)
    assert before.pick_logit.iloc[0] != 0
    np.testing.assert_allclose(before.pick_logit, -after.pick_logit)
    np.testing.assert_allclose(before.elo_gap, after.elo_gap)
