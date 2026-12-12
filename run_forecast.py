"""Replay a set of annual Oracle's Elixir files in chronological order."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from src.forecast.games import load_games
from src.forecast.metrics import scores, write_results
from src.forecast.replay import evaluate, refit, select


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(inputs, output, validation_start, test_start, jobs=1):
    validation = pd.to_datetime(validation_start, utc=True).normalize()
    test = pd.to_datetime(test_start, utc=True).normalize()
    if not validation < test:
        raise ValueError("Development must start before the test period")
    output.mkdir(parents=True, exist_ok=False)
    games, rejected, sources = load_games(inputs)
    rejected.to_csv(output / "excluded.csv", index=False)
    print(f"{len(games)} eligible games, {len(rejected)} excluded", flush=True)
    params, grid = select(games, validation, test, jobs)
    grid.to_csv(output / "validation.csv", index=False)
    # Record the selected settings before scoring any test outcomes.
    manifest = {
        "validation_start": validation.date().isoformat(),
        "test_start": test.date().isoformat(),
        "parameters": params,
        "sources": sources,
        "last_game": str(games.date.max()),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
        },
    }
    save(output / "run.json", manifest)
    print(f"Chosen from development data: {params}", flush=True)
    pred = evaluate(games, test, params)
    write_results(pred, output)
    print(scores(pred).to_string(index=False), flush=True)
    save(output / "refit.json", refit(games, params))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, nargs="+", help="One annual file per season"
    )
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--validation-start", default="2022-01-01")
    parser.add_argument("--test-start", default="2025-01-01")
    parser.add_argument(
        "--jobs", type=int, default=1, help="Parallel workers for development folds"
    )
    args = parser.parse_args()
    run(args.input, args.output, args.validation_start, args.test_start, args.jobs)
