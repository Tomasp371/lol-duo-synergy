"""Contract and chronological isolation tests for the forecasting branch."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from run_forecast import run
from src.clean import PLAYER_POSITIONS
from src.forecast.games import SLOTS, game_rows, group_series, load_games
from src.forecast.metrics import MODELS, calibration, comparisons, scores
from src.forecast.models import Predictor, encode, patch_ages
from src.forecast.replay import evaluate, refit, select, windows

T0 = pd.Timestamp("2025-01-01", tz="UTC")
PARAMS = {"m1_c": 0.01, "m2_c": 0.1, "half_life": 2}


def game(i, day, patch="16.10", reverse=False):
    return [
        {
            "gameid": str(i),
            "league": "X",
            "date": str(T0 + pd.Timedelta(days=day)),
            "patch": patch,
            "teamname": str((side + int(reverse)) % 2),
            "side": ["Blue", "Red"][side],
            "position": role,
            "champion": f"champ{(i + side * 5 + j) % 14}",
            "gamelength": 1830,
            "result": (i + side) % 2,
            "datacompleteness": "complete",
            "golddiffat15": 500,
        }
        for side in range(2)
        for j, role in enumerate(PLAYER_POSITIONS)
    ]


def fixture():
    return pd.DataFrame(
        [
            r
            for i, d in enumerate([-50, -40, -30, -20, -14, -9, -4, 0, 5, 10, 16])
            for r in game(i, d, "16.1" if i < 5 else "16.10")
        ]
    )


@pytest.mark.parametrize(
    "case", ["bad_result", "incomplete", "duplicate", "bad_side", "mirror", "blank"]
)
def test_reject_whole_game(case):
    bad = game(2, -1)
    if case == "bad_result":
        for row in bad:
            row["result"] = 0
    elif case == "incomplete":
        bad.pop()
    elif case == "duplicate":
        bad[0]["position"] = "sup"
    elif case == "bad_side":
        bad[3]["side"] = "Purple"
    elif case == "mirror":
        bad[0]["champion"] = bad[-1]["champion"]
    elif case == "blank":
        bad[4]["patch"] = ""
    good, reject = game_rows(pd.DataFrame(game(1, -2) + bad))
    assert list(good.gameid) == ["1"]
    assert reject.index.tolist() == ["2"]


def test_read_patch_and_reject_repeated_source(tmp_path):
    path = tmp_path / "input.csv"
    fixture().to_csv(path, index=False)
    g, rejected, _ = load_games([path])
    assert set(g.patch) == {"16.1", "16.10"}
    assert rejected.empty
    with pytest.raises(ValueError, match="Duplicate"):
        load_games([path, path])


def test_ages_include_minor_gaps_and_roll_over():
    ages = patch_ages(np.array(["16.10", "16.1", "16.02", "15.24", "16.10"]))
    np.testing.assert_array_equal(ages, [0, 9, 8, 10, 0])
    assert np.exp2(-ages[2] / 4) == 0.25


def test_features_use_only_the_two_sets():
    frame, _ = game_rows(fixture())
    x, vocab, _ = encode(frame)
    assert (x.getnnz(axis=1) == 10).all()
    assert set(x.data) == {-1, 1} and (x.sum(axis=1) == 0).all()
    frame[SLOTS] = frame[SLOTS[5:] + SLOTS[:5]].to_numpy()
    rev, _, _ = encode(frame, vocab)
    assert (rev + x).nnz == 0
    frame.loc[0, "Blue_top"] = "UnseenChampion"
    adjusted, _, unknown = encode(frame, vocab)
    assert unknown.sum() == 1 and adjusted[0].nnz == 9


def test_two_day_side_swapped_series_and_embargo():
    raw = game(1, -8) + game(2, -1) + game(3, 6) + game(4, 7, reverse=True) + game(5, 11)
    g = group_series(game_rows(pd.DataFrame(raw))[0])
    a, b = list(windows(g, T0, T0 + pd.Timedelta(days=14)))
    assert a[1].gameid.tolist() == ["1"]
    assert a[2].gameid.tolist() == ["3", "4"]
    assert not set(a[2].series) & set(b[1].series)
    assert b[2].gameid.tolist() == ["5"]


def test_future_mutations_cannot_change_earlier_forecasts_or_tuning():
    raw = fixture()
    games = group_series(game_rows(raw)[0])
    later = raw.date >= str(T0)
    raw.loc[later, "result"] = 1 - raw.loc[later, "result"]
    raw.loc[raw.gameid == "10", "champion"] = "future_" + raw.champion
    raw["golddiffat15"] = -2000
    new = group_series(game_rows(raw.sample(frac=1, random_state=17))[0])
    a, b = [select(g, T0 - pd.Timedelta(days=15), T0) for g in (games, new)]
    pd.testing.assert_frame_equal(a[1], b[1])
    a, b = [evaluate(g, T0, PARAMS) for g in (games, new)]
    pd.testing.assert_frame_equal(
        a.loc[a.cutoff.eq(T0), list(MODELS)], b.loc[b.cutoff.eq(T0), list(MODELS)]
    )
    assert a.M0.iloc[0] == pytest.approx(3 / 7)
    assert a.M2.iloc[0] != pytest.approx(a.M1.iloc[0])


def test_refit_is_portable_and_invariant_to_pick_order():
    games = group_series(game_rows(fixture())[0])
    params = refit(games[games.end < T0 - pd.Timedelta(days=1)], PARAMS)
    pred = evaluate(games, T0, PARAMS)
    row = pred.iloc[0]
    blue, red = row[SLOTS[:5]], row[SLOTS[5:]]
    for name in MODELS:
        model = Predictor(**params[name])
        assert model.predict(blue[::-1], red) == pytest.approx(row[name])
        assert model.predict(red, blue) == pytest.approx(
            expit(2 * model.intercept - np.log(row[name] / (1 - row[name])))
        )
        with pytest.raises(ValueError):
            model.predict(blue, blue)


def test_score_and_cluster_bootstrap_sign():
    frame = pd.DataFrame(
        {
            "blue_win": [1, 0, 0],
            "series": ["a", "a", "b"],
            "M0": 0.5,
            "M1": [0.8, 0.2, 0.2],
            "M2": [0.9, 0.1, 0.1],
            "recent_side": 0.5,
        }
    )
    assert scores(frame).set_index("model").loc["M2", "brier"] == pytest.approx(0.01)
    assert (calibration(frame).groupby("model").games.sum() == 3).all()
    diff = comparisons(frame, draws=60).iloc[0]
    assert diff.low == pytest.approx(np.log(0.8 / 0.5))
    assert diff.clusters == 2


def test_end_to_end(tmp_path):
    p = tmp_path / "data.csv"
    out = tmp_path / "run"
    fixture().to_csv(p, index=False)
    run([p], out, "2024-12-17", "2025-01-01")
    predictions = pd.read_csv(out / "predictions.csv")
    assert len(predictions) == 4 and predictions.gameid.is_unique
    assert (predictions.last_training_day < predictions.cutoff).all()
    assert set(json.loads((out / "refit.json").read_text())) == set(MODELS)
    assert len(pd.read_csv(out / "validation.csv")) == 20
    with pytest.raises(FileExistsError):
        run([p], out, "2024-12-17", "2025-01-01")


def test_draft_scorer_rejects_typos(tmp_path):
    from predict_draft import predict

    g = group_series(game_rows(fixture())[0])
    file = tmp_path / "refit.json"
    file.write_text(json.dumps(refit(g, PARAMS)))
    blue = ["champ" + str(i) for i in range(5)]
    red = ["champ" + str(i) for i in range(5, 10)]
    probs = predict(blue, red, file)
    assert probs == predict([c.upper() for c in reversed(blue)], red, file)
    assert set(probs) == {"M0", "M1", "M2"}
    with pytest.raises(ValueError, match="Unknown champion"):
        predict(["Typo", *blue[1:]], red, file)
