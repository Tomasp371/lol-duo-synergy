"""Paired scoring on the same games. All probability columns refer to Blue."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.clean import TIER1_LEAGUES

MODELS = ("M0", "M1", "M2", "recent_side")


def losses(truth, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -np.where(truth, np.log(p), np.log1p(-p))


def scores(pred, models=MODELS):
    y = pred.blue_win.to_numpy()
    rows = []
    for name in models:
        p = pred[name].to_numpy()
        rows.append(
            {
                "model": name,
                "games": len(y),
                "blue_rate": y.mean(),
                "mean_prediction": p.mean(),
                "accuracy": ((p >= 0.5) == y).mean(),
                "log_loss": losses(y, p).mean(),
                "brier": np.mean((y - p) ** 2),
            }
        )
    return pd.DataFrame(rows)


def calibration(pred, models=MODELS):
    rows = []
    for model in models:
        # Five percentage point bins. Include 1.0 in the final bin.
        for i, group in pred.groupby((pred[model] * 20).astype(int).clip(upper=19)):
            rows.append(
                {
                    "model": model,
                    "lower": i / 20,
                    "upper": (i + 1) / 20,
                    "games": len(group),
                    "mean_prediction": group[model].mean(),
                    "blue_rate": group.blue_win.mean(),
                }
            )
    return pd.DataFrame(rows)


def comparisons(pred, unit="series", draws=2000, seed=371, pairs=None):
    """Paired cluster bootstrap. Positive differences favor the candidate."""
    y = pred.blue_win.to_numpy()
    results = {}
    if pairs is None:
        pairs = [
            ("M0", "M1"),
            ("M0", "M2"),
            ("M1", "M2"),
            ("recent_side", "M2"),
            ("M0", "recent_side"),
        ]
    for baseline, candidate in pairs:
        b = pred[baseline].to_numpy()
        c = pred[candidate].to_numpy()
        results[baseline, candidate, "log_loss"] = losses(y, b) - losses(y, c)
        results[baseline, candidate, "accuracy"] = ((c >= 0.5) == y).astype(int) - ((b >= 0.5) == y)
    clusters, keys = pd.factorize(pred[unit])
    rng = np.random.default_rng(seed)
    sums = np.array([np.bincount(clusters, weights=diff) for diff in results.values()])
    sizes = np.bincount(clusters)
    samples = []
    for start in range(0, draws, 32):
        picks = rng.integers(len(keys), size=(min(draws - start, 32), len(keys)))
        samples.append(sums[:, picks].sum(axis=2) / sizes[picks].sum(axis=1))
    lower, upper = np.quantile(np.concatenate(samples, axis=1), [0.025, 0.975], axis=1)
    return pd.DataFrame(
        [
            {
                "unit": unit,
                "clusters": len(keys),
                "baseline": b,
                "candidate": c,
                "metric": m,
                "gain": diff.mean(),
                "low": lo,
                "high": hi,
            }
            for ((b, c, m), diff), lo, hi in zip(results.items(), lower, upper)
        ]
    )


def write_results(pred, output):
    pred = pred.copy()
    pred["winner"] = np.where(pred.blue_win == 1, "Blue", "Red")
    for name in MODELS:
        pred[name + "_winner"] = np.where(pred[name] >= 0.5, "Blue", "Red")
    pred.to_csv(output / "predictions.csv", index=False)
    scores(pred).to_csv(output / "metrics.csv", index=False)
    calibration(pred).to_csv(output / "calibration.csv", index=False)
    pd.concat([comparisons(pred, unit) for unit in ("series", "cutoff")]).to_csv(
        output / "comparisons.csv", index=False
    )
    for field, groups in [("year", pred.date.dt.year), ("patch", pred.patch)]:
        pd.concat([scores(g).assign(**{field: key}) for key, g in pred.groupby(groups)]).to_csv(
            output / f"by_{field}.csv", index=False
        )
    # Use the existing report's league definition for a descriptive slice.
    tier = pred[pred.league.str.upper().isin(TIER1_LEAGUES)]
    if not tier.empty:
        scores(tier).to_csv(output / "tier1.csv", index=False)
