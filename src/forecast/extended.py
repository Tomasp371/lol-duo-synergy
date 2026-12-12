"""Select interaction models by rolling development log loss."""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from .interactions import RANKS, SHRINK, additive_projection, learn, rarity
from .metrics import losses
from .replay import fit_models, pack, windows

DESIGNS = {"M3": ("M1", "static"), "M4": ("M2", "static"), "M5": ("M2", "dynamic")}


@threadpool_limits.wrap(limits=1)
def components(cutoff, train, test, params):
    x, y, ages, xt, _, unseen = pack(train, test)
    models = fit_models(x, y, ages, params)
    out = test.assign(
        cutoff=cutoff,
        training_games=len(train),
        last_training_day=train.end.max(),
        unseen_picks=unseen,
        min_pair_history=rarity(x, xt),
    )
    for name, model in models.items():
        if isinstance(model, float):
            out[name] = model
        else:
            out[name] = model.predict_proba(xt)[:, 1]
            out[name + "_intercept"] = model.intercept_[0]
    for kind, family in learn(x, y, ages, models, params).items():
        for rank, embedding in family.items():
            key = f"{kind}_{rank}"
            out[key + "_allies"], out[key + "_counters"] = embedding.scores(xt)
            if kind == "dynamic":
                weights = np.exp2(-ages / params["half_life"])
                out[key + "_projection"] = xt @ additive_projection(embedding, x, weights)
    return out


def replay(games, start, stop, params, jobs):
    with parallel_config(backend="loky", inner_max_num_threads=1):
        frames = Parallel(n_jobs=jobs)(
            delayed(components)(*fold, params) for fold in windows(games, start, stop)
        )
    if not frames:
        raise ValueError("No games to score")
    return pd.concat(frames, ignore_index=True)


def probabilities(frame, name, rank, shrink, allies_only=False):
    base, kind = DESIGNS[name]
    key = f"{kind}_{rank}"
    diff = frame[key + "_allies"].to_numpy()
    if not allies_only:
        diff = diff + frame[key + "_counters"].to_numpy()
    return expit(logit(frame[base].to_numpy()) + shrink * diff)


def choose(development):
    rows, settings = [], {}
    y = development.blue_win.to_numpy()
    for name in DESIGNS:
        for rank in RANKS:
            for shrink in SHRINK:
                p = probabilities(development, name, rank, shrink)
                rows.append(
                    {"model": name, "rank": rank, "shrink": shrink, "log_loss": losses(y, p).mean()}
                )
        best = min((r for r in rows if r["model"] == name), key=lambda r: r["log_loss"])
        settings[name] = {k: best[k] for k in ("rank", "shrink")}
    return settings, pd.DataFrame(rows)


def predict(frame, settings):
    frame = frame.copy()
    for name, config in settings.items():
        frame[name] = probabilities(frame, name, **config)
        frame[name + "_allies"] = probabilities(frame, name, **config, allies_only=True)
    spec = settings["M5"]
    correction = spec["shrink"] * frame[f"dynamic_{spec['rank']}_projection"]
    frame["M5_residual"] = expit(logit(frame.M5) - correction)
    return frame


@threadpool_limits.wrap(limits=1)
def refit_extended(games, params, settings):
    """Export all-history point estimates, separate from replay predictions."""
    from .replay import refit

    fitted = refit(games, params)
    x, y, ages, _, vocab, _ = pack(games, games.iloc[:1])
    families = learn(x, y, ages, fit_models(x, y, ages, params), params)
    fitted["vocabulary"] = vocab.tolist()
    fitted["embeddings"] = {}
    for name, spec in settings.items():
        base, kind = DESIGNS[name]
        rank = spec["rank"]
        key = f"{kind}_{rank}"
        fitted["embeddings"][key] = families[kind][rank].export()
        fitted[name] = {"base": base, "embedding": key, "shrink": spec["shrink"]}
    projection = additive_projection(
        families["dynamic"][settings["M5"]["rank"]], x, np.exp2(-ages / params["half_life"])
    )
    fitted["projection"] = (settings["M5"]["shrink"] * projection).tolist()
    return fitted
