"""Weekly M0–M6 replay on Oracle's Elixir annual player exports."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from run_forecast import save
from src.clean import TIER1_LEAGUES
from src.forecast.bayes import replay_bayes
from src.forecast.diagnostics import summarize_draws
from src.forecast.extended import choose, predict, refit_extended, replay
from src.forecast.games import load_games
from src.forecast.metrics import calibration, comparisons, scores
from src.forecast.replay import select

PRIMARY = [f"M{i}" for i in range(7)]
MODELS = PRIMARY + ["M3_allies", "M4_allies", "M5_allies", "recent_side", "M5_residual"]
PAIRS = [
    ("M0", "M2"),
    ("M1", "M2"),
    ("M1", "M3"),
    ("M2", "M4"),
    ("M4", "M5"),
    ("M2", "M5"),
    ("M5", "M6"),
    ("M2", "M6"),
    ("M0", "M6"),
    ("M2", "M5_residual"),
    ("M5", "M5_residual"),
    ("M1", "M3_allies"),
    ("M3_allies", "M3"),
    ("M2", "M4_allies"),
    ("M4_allies", "M4"),
    ("M2", "M5_allies"),
    ("M5_allies", "M5"),
]
SAMPLER = {"chains": 4, "warmup": 96, "draws": 384, "seed": 371}
DAY = pd.Timedelta(days=1)


def game_numbers(inputs):
    """For reporting only. Keep the source game number out of the model."""
    pieces = []
    for path in inputs:
        part = pd.read_csv(
            path, usecols=lambda s: s in ("gameid", "game"), dtype=str, keep_default_na=False
        )
        if "game" in part:
            pieces.append(part.drop_duplicates())
    if not pieces:
        return pd.Series(dtype=float)
    raw = pd.concat(pieces)
    valid = ~raw.gameid.duplicated(keep=False)
    return pd.to_numeric(raw[valid].set_index("gameid").game, errors="coerce")


def lock(development, params, output):
    specs, grid = choose(development)
    grid.to_csv(output / "interaction_grid.csv", index=False)
    save(output / "design.json", {"strength": params, "interactions": specs, "sampler": SAMPLER})
    dev = predict(development, specs)
    dev.to_csv(output / "development.csv", index=False)
    scores(dev, [m for m in MODELS if m != "M6"]).to_csv(
        output / "development_metrics.csv", index=False
    )
    return specs


def report(pred, numbers, output):
    draws = output / "draws"
    pred, diagnostics = summarize_draws(pred, draws)
    diagnostics.to_csv(output / "diagnostics.csv", index=False)
    shutil.copyfile(draws / "posterior.npz", output / "posterior.npz")
    pred["game_number"] = pred.gameid.map(numbers)
    for name in [*PRIMARY, "blue_win"]:
        pred["winner" if name == "blue_win" else name + "_winner"] = np.where(
            pred[name] >= 0.5, "Blue", "Red"
        )
    halves = ["M6_first_half", "M6_second_half"]
    scores(pred, halves).to_csv(output / "chain_check.csv", index=False)
    pred.to_csv(output / "predictions.csv", index=False)
    table = scores(pred, MODELS)
    table.to_csv(output / "metrics.csv", index=False)
    calibration(pred, MODELS).to_csv(output / "calibration.csv", index=False)
    pd.concat([comparisons(pred, unit, pairs=PAIRS) for unit in ("series", "cutoff")]).to_csv(
        output / "comparisons.csv", index=False
    )
    buckets = {
        "tier1": pred.league.str.upper().isin(TIER1_LEAGUES),
        "unseen_pick": pred.unseen_picks > 0,
        "unseen_pair": pred.min_pair_history == 0,
        "rare_pair": pred.min_pair_history < 15,
        "established_pairs": pred.min_pair_history >= 15,
    }
    for year in pred.date.dt.year.unique():
        buckets[str(year)] = pred.date.dt.year == year
        for label, mask in (("first", pred.game_number == 1), ("later", pred.game_number > 1)):
            buckets[f"{year}_{label}"] = buckets[str(year)] & mask
    pd.concat(
        [
            scores(pred[mask], PRIMARY + ["M5_residual"]).assign(subset=key)
            for key, mask in buckets.items()
            if mask.any()
        ]
    ).to_csv(output / "slices.csv", index=False)
    pd.concat([scores(g, PRIMARY).assign(patch=key) for key, g in pred.groupby("patch")]).to_csv(
        output / "by_patch.csv", index=False
    )
    print(table.to_string(index=False), flush=True)
    if (diagnostics.divergences > 0).any() or (diagnostics.global_max_rhat > 1.01).any():
        print("Review sampler diagnostics before interpreting small differences.", flush=True)
    return pred


def run(inputs, output, jobs=1):
    validation, test = (pd.Timestamp(d, tz="UTC") for d in ("2022-01-01", "2025-01-01"))
    output.mkdir(parents=True, exist_ok=False)
    games, rejected, sources = load_games(inputs)
    save(output / "sources.json", sources)
    rejected.to_csv(output / "excluded.csv", index=False)
    params, grid = select(games, validation, test, jobs)
    grid.to_csv(output / "validation.csv", index=False)
    development = replay(games[games.end < test - DAY], validation, test, params, jobs)
    settings = lock(development, params, output)
    print(f"Frozen development settings {settings}", flush=True)
    pred = predict(replay(games, test, games.start.max() + DAY, params, jobs), settings)
    save(output / "refit.json", refit_extended(games, params, settings))
    replay_bayes(games, test, params, output / "draws", jobs, **SAMPLER)
    return report(pred, game_numbers(inputs), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    run(args.input, args.output, args.jobs)
