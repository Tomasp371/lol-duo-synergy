"""Check whether M2's champion effects add predictive value given pre-series team Elo.

Run with the same annual files as run_forecast.py. Both control models include a
Blue intercept learned on earlier weekly forecasts. The augmented control adds
only the signed M2 champion contributions, excluding its weekly side intercept.
Optionally test the additional change in log odds from M2 to M5, using the
extended replay's weekly development and held-out forecasts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from src.clean import TIER1_LEAGUES
from src.forecast.games import load_games
from src.forecast.metrics import comparisons, scores
from src.forecast.models import fit
from src.forecast.replay import pack, windows

# Fixed from the original development sweep in reports/m0-m2.
M2_C, HALF_LIFE = 0.01, 8
# Heuristic controls, fixed before looking at the comparison.
K, SCALE, CARRY = 20, 400, 0.5
FEATURES = {"team": ["elo_gap"], "team_picks": ["elo_gap", "pick_logit"]}


def rating(book, name, year):
    """Team names are case-insensitive across leagues. New names start at zero."""
    value, last_year = book.get(name.casefold(), (0.0, year))
    return value * CARRY ** (year - last_year)


def update(book, completed):
    """Batch games by series completion day to avoid order effects within a day."""
    cols = ["end", "blue_team", "red_team", "blue_win"]
    rows = completed[cols].sort_values("end").itertuples(index=False, name=None)
    for day, games in groupby(rows, key=lambda row: row[0]):
        changes = defaultdict(float)
        for _, blue, red, result in games:
            gap = rating(book, blue, day.year) - rating(book, red, day.year)
            delta = K * (result - 1 / (1 + 10 ** (-gap / SCALE)))
            changes[blue.casefold()] += delta
            changes[red.casefold()] -= delta
        for team, change in changes.items():
            book[team] = (rating(book, team, day.year) + change, day.year)


@threadpool_limits.wrap(limits=1)
def weekly_features(games, start, stop):
    """Use only the training rows of each original weekly forecast window."""
    book, last, frames = {}, None, []
    for cutoff, train, test in windows(games, start, stop):
        update(book, train if last is None else train[train.end > last])
        last = train.end.max()
        pred = test[["gameid", "series", "date", "league", "blue_win"]].copy()
        pred["cutoff"] = cutoff
        pred["last_training_day"] = last
        pred["elo_gap"] = [
            (rating(book, b, cutoff.year) - rating(book, r, cutoff.year)) / SCALE
            for b, r in zip(test.blue_team, test.red_team)
        ]
        x, y, ages, xt, _, _ = pack(train, test)
        m2 = fit(x, y, M2_C, np.exp2(-ages / HALF_LIFE))
        pred["pick_logit"] = xt @ m2.coef_[0]
        pred["M2"] = m2.predict_proba(xt)[:, 1]
        frames.append(pred)
    if not frames:
        raise ValueError("No forecast games in this period")
    return pd.concat(frames, ignore_index=True)


def add_interactions(frame, path):
    """Accept only forecasts for exactly the same games, outcomes and windows."""
    source = pd.read_csv(
        path,
        usecols=lambda c: c in ("gameid", "cutoff", "blue_win", "M2", "M5", "M5_residual"),
        dtype={"gameid": str},
        keep_default_na=False,
    )
    if not source.gameid.is_unique or set(source.gameid) != set(frame.gameid):
        raise ValueError(f"Game identifiers disagree in {path}")
    source = source.set_index("gameid").loc[frame.gameid].reset_index()
    if (
        not pd.to_datetime(source.cutoff, utc=True).eq(frame.cutoff).all()
        or not source.blue_win.eq(frame.blue_win).all()
        or not np.allclose(source.M2, frame.M2, rtol=0, atol=1e-9)
        or not source.M5.between(0, 1, inclusive="neither").all()
    ):
        raise ValueError(f"Invalid or mismatched forecasts in {path}")
    if "M5_residual" in source:
        if not source.M5_residual.between(0, 1, inclusive="neither").all():
            raise ValueError("Invalid residual forecast")
        frame = frame.assign(residual_logit=logit(source.M5_residual) - logit(source.M2))
    # M2 and M5 share a side intercept, which cancels in this difference.
    return frame.assign(interaction_logit=logit(source.M5) - logit(source.M2))


def evaluate_control(games, validation, test, extended=None):
    """Fit both calibrations on development outcomes only and freeze for testing."""
    if validation >= test:
        raise ValueError("Development must start before the test period")
    day = pd.Timedelta(days=1)
    dev = weekly_features(games[games.end < test - day], validation, test)
    features = FEATURES.copy()
    extra = {}
    if extended:
        dev = add_interactions(dev, extended / "development.csv")
        features["team_interactions"] = [*features["team_picks"], "interaction_logit"]
        extra["extended_sha256"] = {
            filename: hashlib.sha256((extended / filename).read_bytes()).hexdigest()
            for filename in ("development.csv", "predictions.csv")
        }
    models = {name: fit(dev[cols], dev.blue_win, 1.0) for name, cols in features.items()}
    pred = weekly_features(games, test, games.start.max() + day)
    if extended:
        pred = add_interactions(pred, extended / "predictions.csv")
    coefficients = {}
    for name, cols in features.items():
        model = models[name]
        pred[name] = model.predict_proba(pred[cols])[:, 1]
        coefficients[name] = {
            "intercept": float(model.intercept_[0]),
            **dict(zip(cols, model.coef_[0].tolist())),
        }
    if "residual_logit" in pred:
        # Post-hoc fixed offset, deliberately separate from calibrated controls.
        pred["team_residual"] = expit(logit(pred.team_picks) + pred.residual_logit)
    return pred, {
        "validation_start": str(validation.date()),
        "test_start": str(test.date()),
        "development_games": len(dev),
        "development_weeks": dev.cutoff.nunique(),
        "m2_c": M2_C,
        "half_life": HALF_LIFE,
        "elo_k": K,
        "elo_scale": SCALE,
        "annual_carry": CARRY,
        "calibration_c": 1.0,
        "coefficients": coefficients,
        **extra,
    }


def report(pred, manifest, output):
    """Summarize paired changes on the same games. Positive gains favor adding picks."""
    output.mkdir(parents=True, exist_ok=False)
    models = ["M2", *manifest["coefficients"]]
    pairs = [("team", "team_picks")]
    if "team_interactions" in models:
        pairs.append(("team_picks", "team_interactions"))
    if "team_residual" in pred:
        models.append("team_residual")
        pairs.append(("team_picks", "team_residual"))
    tables = scores(pred, models=models)
    tables.to_csv(output / "metrics.csv", index=False)
    pred.to_csv(output / "predictions.csv", index=False)
    paired = pd.concat([comparisons(pred, unit=unit, pairs=pairs) for unit in ("series", "cutoff")])
    paired.to_csv(output / "comparisons.csv", index=False)
    pd.concat(
        [
            scores(group, models=models).assign(year=year)
            for year, group in pred.groupby(pred.date.dt.year)
        ]
    ).to_csv(output / "by_year.csv", index=False)
    tier = pred[pred.league.str.upper().isin(TIER1_LEAGUES)]
    if not tier.empty:
        scores(tier, models=models).to_csv(output / "tier1.csv", index=False)
    (output / "run.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(tables.to_string(index=False))
    print(paired.to_string(index=False))


def export_ratings(games, coefficients, output):
    """Freeze a snapshot for hypothetical new drafts at the last observed date."""
    book = {}
    update(book, games)
    year = games.date.max().year
    snapshot = {
        "through": str(games.date.max().date()),
        "scale": SCALE,
        "ratings": {key: rating(book, key, year) for key in sorted(book)},
        "coefficients": coefficients,
    }
    (output / "ratings.json").write_text(
        json.dumps(snapshot, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, nargs="+")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--extended", type=Path, help="Optional M5 replay directory")
    parser.add_argument("--validation-start", default="2022-01-01")
    parser.add_argument("--test-start", default="2025-01-01")
    args = parser.parse_args()
    games, _, sources = load_games(args.input)
    forecasts, manifest = evaluate_control(
        games,
        pd.to_datetime(args.validation_start, utc=True).normalize(),
        pd.to_datetime(args.test_start, utc=True).normalize(),
        args.extended,
    )
    report(forecasts, {**manifest, "sources": sources}, args.output)
    export_ratings(games, manifest["coefficients"], args.output)
