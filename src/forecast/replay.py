"""Weekly walk-forward validation. Each window uses only older, completed series."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.special import logit
from threadpoolctl import threadpool_limits

from .models import (
    HALF_LIVES,
    PENALTIES,
    Predictor,
    coefficients,
    encode,
    fit,
    patch_ages,
)


def windows(games, start, stop):
    """Group by series start. Leave one full calendar day clear before fitting."""
    for cutoff in pd.date_range(start, stop, inclusive="left", freq="7D"):
        until = min(cutoff + pd.Timedelta(days=7), stop)
        test = games.start.ge(cutoff) & games.start.lt(until)
        if test.any():
            train = games.end.lt(cutoff - pd.Timedelta(days=1))
            if not train.any():
                raise ValueError(f"No training games before {cutoff}")
            yield cutoff, games.loc[train], games.loc[test]


def pack(train, test):
    x, vocab, _ = encode(train)
    xt, _, unseen = encode(test, vocab)
    return (
        x,
        train.blue_win.to_numpy(),
        patch_ages(train.patch.to_numpy(dtype=str)),
        xt,
        vocab,
        unseen,
    )


@threadpool_limits.wrap(limits=1)
def tune_window(cutoff, train, test):
    x, y, ages, xt, _, _ = pack(train, test)
    truth = test.blue_win.to_numpy()
    totals = {}
    for h in (None, *HALF_LIVES):
        weights = None if h is None else np.exp2(-ages / h)
        for c in PENALTIES:
            logits = fit(x, y, c, weights).decision_function(xt)
            totals[(h, c)] = np.logaddexp(0, (1 - 2 * truth) * logits).sum()
    return cutoff, len(test), totals


@threadpool_limits.wrap(limits=1)
def select(games, validation_start, test_start, jobs=1):
    # No label in the test era, even from a series straddling the boundary.
    dev = games[games.end < test_start - pd.Timedelta(days=1)]
    totals = []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=jobs)(
            delayed(tune_window)(*fold) for fold in windows(dev, validation_start, test_start)
        )
    for cutoff, n, losses in results:
        for (h, c), loss in losses.items():
            totals.append(
                {"week": cutoff.date(), "n": n, "half_life": h or 0, "C": c, "loss": loss}
            )
    if not totals:
        raise ValueError("No development folds")
    grid = (
        pd.DataFrame(totals)
        .groupby(["half_life", "C"], as_index=False)
        .agg(games=("n", "sum"), weeks=("week", "size"), total_loss=("loss", "sum"))
    )
    grid["log_loss"] = grid.total_loss / grid.games
    grid = grid.sort_values("log_loss")
    plain = grid[grid.half_life == 0].iloc[0]
    decay = grid[grid.half_life > 0].iloc[0]
    return {"m1_c": float(plain.C), "m2_c": float(decay.C), "half_life": int(decay.half_life)}, grid


def fit_models(x, y, ages, params):
    weights = np.exp2(-ages / params["half_life"])
    return {
        "M0": float(y.mean()),
        "M1": fit(x, y, params["m1_c"]),
        "M2": fit(x, y, params["m2_c"], weights),
        "recent_side": float(np.average(y, weights=weights)),
    }


@threadpool_limits.wrap(limits=1)
def evaluate(games, test_start, params):
    stop = games.start.max() + pd.Timedelta(days=1)
    frames = []
    for cutoff, train, holdout in windows(games, test_start, stop):
        x, y, ages, xt, _, unseen = pack(train, holdout)
        pred = holdout.copy()
        pred["cutoff"] = cutoff
        pred["training_games"] = len(train)
        pred["last_training_day"] = train.end.max()
        pred["unseen_picks"] = unseen
        for name, model in fit_models(x, y, ages, params).items():
            pred[name] = model if isinstance(model, float) else model.predict_proba(xt)[:, 1]
        frames.append(pred)
    if not frames:
        raise ValueError("No games in the test window")
    return pd.concat(frames, ignore_index=True)


@threadpool_limits.wrap(limits=1)
def refit(games, params):
    """Portable parameters for future drafts, separate from the scored forecasts."""
    x, vocab, _ = encode(games)
    y = games.blue_win.to_numpy()
    models = fit_models(x, y, patch_ages(games.patch.to_numpy(dtype=str)), params)
    return {
        name: asdict(
            Predictor(float(logit(model)), {})
            if isinstance(model, float)
            else coefficients(model, vocab)
        )
        for name, model in models.items()
    }
