"""Role assignments are retrospective. All statistics must still be prospective."""

import numpy as np
import pandas as pd
import pytest

from role_control import (
    FLAGS,
    LIFTS,
    MODELS,
    History,
    evaluate_control,
    weekly_features,
)
from src.forecast.games import SIDES, SLOTS
from src.synergy import PAIR_MODES, compute_synergy

T0 = pd.Timestamp("2025-01-01", tz="UTC")
DAY = pd.Timedelta(days=1)


def fixture():
    rows = []
    for i in range(100):
        # Four common Blue combinations in both lanes. Red has no other partners.
        row = {col: col for col in SLOTS}
        for a, b in PAIR_MODES.values():
            row[f"Blue_{a}"] += str(i % 2)
            row[f"Blue_{b}"] += str((i // 2) % 2)
        day = T0 + DAY * (i - 90)
        rows.append(
            dict(
                row,
                gameid=str(i),
                series=str(i),
                patch="14.1",
                start=day,
                end=day,
                blue_win=int(i % 4 in (0, 3)),
            )
        )
    return pd.DataFrame(rows)


def player_rows(games):
    rows = []
    for side in SIDES:
        for a, b in PAIR_MODES.values():
            for role in (a, b):
                rows.append(
                    games[["gameid"]].assign(
                        side=side,
                        position=role,
                        champion=games[f"{side}_{role}"],
                        result=games.blue_win if side == "Blue" else 1 - games.blue_win,
                        golddiffat15=np.nan,
                    )
                )
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("mode", PAIR_MODES)
def test_online_counts_and_lift_match_existing_analyzer(mode):
    train = fixture().iloc[:80]
    history = History()
    history.update(train.iloc[:49])
    history.update(train.iloc[49:])
    reference = compute_synergy(player_rows(train), pair_mode=mode)
    assert len(reference) == 4
    a, b = PAIR_MODES[mode]
    for row in reference.itertuples():
        ca, cb = row.champion_a, row.champion_b
        assert history.counts[mode, ca, cb] == [row.games, row.wins]
        assert history.counts[a, ca][0] == row.champ_a_games
        assert history.counts[b, cb][0] == row.champ_b_games
        assert history.lift(mode, ca, cb) == pytest.approx(row.smoothed_lift)
    assert history.lift(mode, "Red_" + a, "Red_" + b) is None
    assert history.lift(mode, "unseen", "unseen") is None


def test_swap_reverses_missing_and_lift_differences():
    games = fixture()
    history = History()
    history.update(games.iloc[:80])
    sample = games.iloc[80:].copy()
    swapped = sample.copy()
    swapped[SLOTS] = sample[SLOTS[5:] + SLOTS[:5]].to_numpy()
    history.add_features(sample)
    history.add_features(swapped)
    for col in FLAGS + LIFTS:
        assert sample[col].ne(0).all()
        np.testing.assert_allclose(sample[col], -swapped[col])


def test_same_week_and_future_labels_do_not_affect_forecasts_or_calibration():
    games = fixture()
    # The series began before development ends but completes within the gap.
    games.loc[88, "end"] = T0 - DAY
    altered = games.copy()
    future = games.end >= T0 - DAY
    altered.loc[future, "blue_win"] = 1 - games.loc[future, "blue_win"]
    a, am = evaluate_control(games, T0 - 20 * DAY, T0)
    b, bm = evaluate_control(altered, T0 - 20 * DAY, T0)
    assert am == bm
    assert am["development_games"] == 18
    assert a.loc[a.cutoff.eq(T0), "training_games"].eq(88).all()
    cols = MODELS + FLAGS + LIFTS
    pd.testing.assert_frame_equal(a.loc[a.cutoff.eq(T0), cols], b.loc[b.cutoff.eq(T0), cols])


def test_role_changes_affect_role_features_only():
    games = fixture()
    swapped = games.copy()
    swapped.loc[90, ["Blue_bot", "Blue_sup"]] = games.loc[90, ["Blue_sup", "Blue_bot"]].to_numpy()
    a, b = [weekly_features(g, T0, T0 + 7 * DAY, include_m2=True) for g in (games, swapped)]
    np.testing.assert_allclose(a.M2, b.M2)
    assert a.unseen_roles.iloc[0] == 0 and b.unseen_roles.iloc[0] == 2
    assert a.Blue_bot_sup_missing.iloc[0] == 0 and b.Blue_bot_sup_missing.iloc[0] == 1
    np.testing.assert_allclose(a.mid_jng_lift_gap, b.mid_jng_lift_gap)
