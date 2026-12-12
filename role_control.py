"""Replay final role assignments and historical duo lifts as a separate control.

Final positions need not be known when picks lock. Never use these forecasts as
the unordered ten-pick model. Both control calibrations and tuning end before
the test period. Historical counts and champion strengths update weekly.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from src.forecast.games import SIDES, SLOTS, load_games
from src.forecast.metrics import calibration, comparisons, scores
from src.forecast.models import encode, fit, patch_ages
from src.forecast.replay import windows
from src.synergy import PAIR_MODES

# Fixed at the original M2 development settings. Duo thresholds match src.synergy.
PICK_C, HALF_LIFE, CALIBRATION_C = 0.01, 8, 1.0
MIN_CHAMP, MIN_DUO, MIN_OTHER, SHRINKAGE = 30, 15, 10, 20.0
FLAGS = [f"{mode}_missing_gap" for mode in PAIR_MODES]
LIFTS = [f"{mode}_lift_gap" for mode in PAIR_MODES]
FEATURES = {
    "roles": ["role_logit"],
    "roles_flags": ["role_logit", *FLAGS],
    "roles_duos": ["role_logit", *FLAGS, *LIFTS],
}
MODELS = ["M2", "raw_roles", *FEATURES]
PAIRS = [("M2", "raw_roles"), ("roles", "roles_duos"), ("roles_flags", "roles_duos")]


class History:
    """Incremental, unweighted player and pair counts pooled across both sides."""

    def __init__(self):
        self.counts = defaultdict(lambda: [0, 0])

    def update(self, completed):
        for mode, (a, b) in PAIR_MODES.items():
            for side in SIDES:
                cols = [f"{side}_{a}", f"{side}_{b}", "blue_win"]
                for ca, cb, blue_win in completed[cols].itertuples(index=False, name=None):
                    win = blue_win if side == "Blue" else 1 - blue_win
                    for key in ((a, ca), (b, cb), (mode, ca, cb)):
                        counts = self.counts[key]
                        counts[0] += 1
                        counts[1] += win

    def lift(self, mode, ca, cb):
        """Return src.synergy's smoothed, leave-pair-out lift or None."""
        a, b = PAIR_MODES[mode]
        n, wins = self.counts.get((mode, ca, cb), (0, 0))
        na, wa = self.counts.get((a, ca), (0, 0))
        nb, wb = self.counts.get((b, cb), (0, 0))
        if n < MIN_DUO or min(na, nb) < MIN_CHAMP or min(na, nb) - n < MIN_OTHER:
            return None
        expected = (wa - wins) / (na - n) + (wb - wins) / (nb - n) - 0.5
        return n / (n + SHRINKAGE) * (wins / n - min(1.0, max(0.0, expected)))

    def add_features(self, pred):
        for mode, (a, b) in PAIR_MODES.items():
            for side in SIDES:
                vals = [
                    self.lift(mode, ca, cb)
                    for ca, cb in zip(pred[f"{side}_{a}"], pred[f"{side}_{b}"])
                ]
                col = f"{side}_{mode}"
                pred[col + "_missing"] = [int(x is None) for x in vals]
                pred[col + "_lift"] = [0.0 if x is None else x for x in vals]
            for feature in ("lift", "missing"):
                name = f"{mode}_{feature}"
                pred[name + "_gap"] = pred["Blue_" + name] - pred["Red_" + name]


@threadpool_limits.wrap(limits=1)
def weekly_features(games, start, stop, include_m2=False):
    """Freeze all features at the weekly cutoff, with one full day clear."""
    tokens = games[SLOTS].copy()
    for col in SLOTS:
        tokens[col] = col.split("_")[1] + ":" + tokens[col]
    history, last, frames = History(), None, []
    for cutoff, train, test in windows(games, start, stop):
        history.update(train if last is None else train[train.end > last])
        last = train.end.max()
        pred = test.copy()
        pred["cutoff"] = cutoff
        pred["last_training_day"] = last
        pred["training_games"] = len(train)
        weights = np.exp2(-patch_ages(train.patch.to_numpy(dtype=str)) / HALF_LIFE)
        x, vocab, _ = encode(tokens.loc[train.index])
        xt, _, unseen = encode(tokens.loc[test.index], vocab)
        pred["unseen_roles"] = unseen
        pred["role_logit"] = fit(x, train.blue_win, PICK_C, weights).decision_function(xt)
        pred["raw_roles"] = expit(pred.role_logit)
        if include_m2:
            x, vocab, _ = encode(train)
            xt, _, _ = encode(test, vocab)
            pred["M2"] = fit(x, train.blue_win, PICK_C, weights).predict_proba(xt)[:, 1]
        history.add_features(pred)
        frames.append(pred)
    if not frames:
        raise ValueError("No forecast games in this period")
    return pd.concat(frames, ignore_index=True)


def evaluate_control(games, validation, test):
    if validation >= test:
        raise ValueError("Development must start before the test period")
    day = pd.Timedelta(days=1)
    dev = weekly_features(games[games.end < test - day], validation, test)
    models = {name: fit(dev[cols], dev.blue_win, CALIBRATION_C) for name, cols in FEATURES.items()}
    pred = weekly_features(games, test, games.start.max() + day, include_m2=True)
    coefficients = {}
    for name, cols in FEATURES.items():
        model = models[name]
        pred[name] = model.predict_proba(pred[cols])[:, 1]
        coefficients[name] = {
            "intercept": float(model.intercept_[0]),
            **dict(zip(cols, model.coef_[0].tolist())),
        }
    return pred, {
        "validation_start": str(validation.date()),
        "test_start": str(test.date()),
        "development_games": len(dev),
        "development_weeks": dev.cutoff.nunique(),
        "pick_c": PICK_C,
        "half_life": HALF_LIFE,
        "calibration_c": CALIBRATION_C,
        "min_champ_games": MIN_CHAMP,
        "min_duo_games": MIN_DUO,
        "min_other_games": MIN_OTHER,
        "shrinkage_k": SHRINKAGE,
        "coefficients": coefficients,
    }


def duo_gaps(pred, draws=2000):
    """Exploratory win rates for the side with the larger mean of two duo lifts."""
    missing = [f"{side}_{mode}_missing" for side in SIDES for mode in PAIR_MODES]
    covered = ~pred[missing].any(axis=1)
    gap = pred[LIFTS].mean(axis=1)
    correct = (gap > 0) == pred.blue_win
    rows = []
    for lo, hi in [
        (0, np.inf),
        (0, 0.005),
        (0.005, 0.015),
        (0.015, 0.025),
        (0.025, 0.05),
        (0.05, 0.1),
        (0.1, np.inf),
    ]:
        keep = covered & gap.ne(0) & gap.abs().ge(lo) & gap.abs().lt(hi)
        if not keep.any():
            continue
        ids, groups = pd.factorize(pred.loc[keep, "series"])
        wins = np.bincount(ids, weights=correct[keep])
        count = np.bincount(ids)
        rng = np.random.default_rng(371)
        sample = []
        for i in range(0, draws, 32):
            idx = rng.integers(len(groups), size=(min(draws - i, 32), len(groups)))
            sample.extend(wins[idx].sum(axis=1) / count[idx].sum(axis=1))
        low, high = np.quantile(sample, [0.025, 0.975])
        rows.append(
            {
                "min_gap": lo,
                "max_gap": hi,
                "games": int(keep.sum()),
                "wins": int(wins.sum()),
                "win_rate": correct[keep].mean(),
                "low": low,
                "high": high,
            }
        )
    return pd.DataFrame(rows)


def report(pred, manifest, output):
    output.mkdir(parents=True, exist_ok=False)
    pred["winner"] = np.where(pred.blue_win == 1, "Blue", "Red")
    for name in MODELS:
        pred[name + "_winner"] = np.where(pred[name] >= 0.5, "Blue", "Red")
    pred.to_csv(output / "predictions.csv", index=False)
    duo_gaps(pred).to_csv(output / "duo_gaps.csv", index=False)
    tables = scores(pred, models=MODELS)
    tables.to_csv(output / "metrics.csv", index=False)
    calibration(pred, models=MODELS).to_csv(output / "calibration.csv", index=False)
    paired = pd.concat([comparisons(pred, unit=unit, pairs=PAIRS) for unit in ("series", "cutoff")])
    paired.to_csv(output / "comparisons.csv", index=False)
    pd.concat(
        [
            scores(group, models=MODELS).assign(year=year)
            for year, group in pred.groupby(pred.date.dt.year)
        ]
    ).to_csv(output / "by_year.csv", index=False)
    (output / "run.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(tables.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, nargs="+")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--validation-start", default="2022-01-01")
    parser.add_argument("--test-start", default="2025-01-01")
    args = parser.parse_args()
    games, _, sources = load_games(args.input)
    forecasts, manifest = evaluate_control(
        games,
        pd.to_datetime(args.validation_start, utc=True).normalize(),
        pd.to_datetime(args.test_start, utc=True).normalize(),
    )
    report(forecasts, {**manifest, "sources": sources}, args.output)
