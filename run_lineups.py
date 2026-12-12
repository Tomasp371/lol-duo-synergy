"""Out-of-time experiments with known starters. Oracle's Elixir inputs only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from run_forecast import save
from src.clean import TIER1_LEAGUES
from src.forecast.games import SLOTS, load_games
from src.forecast.inventory import audit, coverage
from src.forecast.lineups import extract
from src.forecast.metrics import calibration, comparisons, scores
from src.forecast.models import fit
from team_control import weekly_features

BASE = ["elo_gap", "pick_logit"]
EXPERIENCE = BASE + ["experience"]
LINEUP = EXPERIENCE + ["team_form", "lineup_form", "shared_games", "roster_games"]
PROFICIENCY = LINEUP + ["comfort", "specialist"]
FULL = PROFICIENCY + ["gold_form"]
SPECS = {
    "matched_base": BASE,
    "M7": EXPERIENCE,
    "team_form_only": EXPERIENCE + ["team_form"],
    "players": EXPERIENCE + ["team_form", "lineup_form"],
    "M8": LINEUP,
    "opposite": LINEUP + ["opposite_comfort"],
    "familiarity": LINEUP + ["comfort"],
    "M9": PROFICIENCY,
    "M10": FULL,
    "M11": FULL,
}
NO_PICKS = [
    "elo_gap",
    "experience",
    "team_form",
    "lineup_form",
    "shared_games",
    "roster_games",
    "gold_form",
]
PRIMARY = ["team_picks", "M7", "M8", "M9", "M10", "M11"]
PAIRS = [
    ("team_picks", "M7"),
    ("matched_base", "M7"),
    ("M7", "team_form_only"),
    ("team_form_only", "players"),
    ("players", "M8"),
    ("M7", "M8"),
    ("M8", "opposite"),
    ("M8", "familiarity"),
    ("familiarity", "M9"),
    ("M8", "M9"),
    ("M9", "M10"),
    ("M10", "M11"),
    ("team_picks", "M10"),
    ("team_picks", "M11"),
    ("no_picks", "M10"),
    ("no_picks", "known_roster_picks"),
    ("M2", "adjusted_draft"),
]
ONE_DAY = pd.Timedelta(days=1)
DEV, TEST = (pd.Timestamp(s, tz="UTC") for s in ("2022-01-01", "2025-01-01"))


def assemble(games, base, history):
    out = base.merge(history, on=["gameid", "cutoff"], how="inner", validate="one_to_one")
    if len(out) != len(base) or len(out) != len(history):
        raise ValueError("Expected identical game identifiers and cutoffs")
    metadata = games[["gameid", "start", "end", "patch", "blue_team", "red_team", *SLOTS]]
    return out.merge(metadata, on="gameid", how="left", validate="one_to_one")


@threadpool_limits.wrap(limits=1)
def estimate(dev, test):
    """Calibrations and the tree model are frozen before the evaluation period."""
    if dev.end.max() >= test.cutoff.min() - ONE_DAY:
        raise ValueError("Calibration crosses the time boundary")
    if set(dev.series) & set(test.series):
        raise ValueError("Overlapping series")
    out = test.copy()
    full = dev[dev.players_complete]
    valid = test.players_complete
    coefficients = {}

    def logistic(label, cols, train):
        model = fit(train[cols], train.blue_win, 1.0)
        coefficients[label] = {
            "intercept": float(model.intercept_[0]),
            **dict(zip(cols, model.coef_[0].tolist())),
        }
        return model.predict_proba(test[cols])[:, 1]

    out["team"] = logistic("team", ["elo_gap"], dev)
    out["team_picks"] = logistic("team_picks", BASE, dev)
    out["adjusted_draft"] = logistic("adjusted_draft", ["adjusted_picks"], dev)
    for name, cols in {
        **SPECS,
        "no_picks": NO_PICKS,
        "known_roster_picks": NO_PICKS + ["pick_logit"],
    }.items():
        if name == "M11":
            settings = {
                "learning_rate": 0.06,
                "max_iter": 120,
                "max_leaf_nodes": 7,
                "min_samples_leaf": 150,
                "l2_regularization": 10.0,
                "early_stopping": False,
                "random_state": 371,
            }
            tree = HistGradientBoostingClassifier(**settings).fit(full[cols], full.blue_win)
            p = tree.predict_proba(test[cols])[:, 1]
            coefficients[name] = {"features": cols, "settings": settings}
        else:
            p = logistic(name, cols, full)
        # Never treat a missing identity as a rookie. Preserve the 20,000-game denominator.
        fallback = "team" if name == "no_picks" else "team_picks"
        out[name] = np.where(valid, p, out[fallback])
    return out, coefficients


def report(dev, test, output):
    # Earlier chronological check. No grid search or selection on replay outcomes.
    lock = pd.Timestamp("2024-01-01", tz="UTC")
    valid, _ = estimate(dev[dev.end < lock - ONE_DAY], dev[dev.cutoff >= lock])
    pred, coefficients = estimate(dev, test)
    names = ["M2", *coefficients]
    scores(valid, names).to_csv(output / "development_check.csv", index=False)
    save(output / "parameters.json", coefficients)
    result = scores(pred, names)
    result.to_csv(output / "metrics.csv", index=False)
    calibration(pred, PRIMARY).to_csv(output / "calibration.csv", index=False)
    paired = pd.concat([comparisons(pred, unit, pairs=PAIRS) for unit in ("series", "cutoff")])
    paired.to_csv(output / "comparisons.csv", index=False)
    complete = pred.players_complete
    groups = {
        "complete": complete,
        "missing": ~complete,
        "tier1": pred.league.str.upper().isin(TIER1_LEAGUES),
        "outside_tier1": ~pred.league.str.upper().isin(TIER1_LEAGUES),
        "veterans": complete & (pred.min_career >= 30),
        "new_player": complete & (pred.min_career == 0),
        "all_picks_10": complete & (pred.min_comfort >= 10),
        "new_lineup": complete & (pred[["blue_roster_games", "red_roster_games"]].min(axis=1) == 0),
        "player_moved": complete & (pred.changed_teams > 0),
        "2025": pred.date.dt.year == 2025,
        "2026": pred.date.dt.year == 2026,
    }
    pd.concat(
        [
            scores(pred[mask], PRIMARY + ["no_picks", "known_roster_picks"]).assign(subset=key)
            for key, mask in groups.items()
            if mask.any()
        ]
    ).to_csv(output / "slices.csv", index=False)
    focus = pred[groups["tier1"]]
    if len(focus):
        comparisons(
            focus,
            pairs=[("team_picks", "M7"), ("team_picks", "M10"), ("M9", "M10"), ("no_picks", "M10")],
        ).to_csv(output / "tier1_comparisons.csv", index=False)
    pred["winner"] = np.where(pred.blue_win, "Blue", "Red")
    pred["sample"] = "organized"
    for m in PRIMARY:
        pred[m + "_winner"] = np.where(pred[m] >= 0.5, "Blue", "Red")
    first = [
        "gameid",
        "date",
        "league",
        "patch",
        "blue_team",
        "red_team",
        "winner",
        "blue_win",
        "M2",
        "team",
        *PRIMARY,
        "players_complete",
        "sample",
        *SLOTS,
    ]
    pred[first + [c for c in pred if c not in first]].to_csv(
        output / "predictions.csv", index=False
    )
    print(result.to_string(index=False))
    return pred


def run(paths, output, jobs):
    output.mkdir(parents=True, exist_ok=False)
    games, rejected, sources = load_games(paths)
    save(output / "sources.json", sources)
    rejected.to_csv(output / "excluded.csv", index=False)
    games = audit(paths, games, output)
    coverage(games, output)
    frames = []
    for label, g, start, stop in [
        ("development", games[games.end < TEST - ONE_DAY], DEV, TEST),
        ("replay", games, TEST, games.start.max() + ONE_DAY),
    ]:
        history, data = extract(g, start, stop, jobs)
        data.to_csv(output / f"{label}_support.csv", index=False)
        base = weekly_features(g, start, stop)
        frames.append(assemble(g, base, history))
    return report(*frames, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    run(args.input, args.output, args.jobs)
