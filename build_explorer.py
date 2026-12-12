"""Bundle a completed replay as a standalone HTML document. No web server required."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.forecast.games import SLOTS

MODELS = {
    "M0": "Side only",
    "M1": "Individual picks",
    "M2": "Patch-weighted picks",
    "M3": "Static interactions",
    "M4": "Recent picks + static interactions",
    "M5": "Recent picks + changing interactions",
    "M6": "Bayesian model",
}
TEAM = {
    "team": "Team rating",
    "team_picks": "Team + picks",
    "team_interactions": "Team + picks + interactions",
}
BOUNDS = ["M6_low", "M6_high"]


def load(source, team=None):
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    models = MODELS.copy()
    if "M6" not in frame:
        models.pop("M6")
    if not frame.gameid.is_unique or frame.empty or not frame.blue_win.isin(["0", "1"]).all():
        raise ValueError("Expected one result per game")
    if team:
        extra = pd.read_csv(team, dtype=str, keep_default_na=False)
        controls = TEAM.copy()
        if "team_residual" in extra:
            controls["team_residual"] = "Team + residual (exploratory)"
        keys = ["gameid", "blue_win", "cutoff"]
        frame = frame.merge(
            extra[keys + list(controls)],
            how="outer",
            on=keys,
            validate="one_to_one",
            indicator=True,
        )
        if not frame["_merge"].eq("both").all():
            raise ValueError("Team forecasts must match every game, result and weekly cutoff")
        models.update(controls)
    if "M5_residual" in frame:
        models["M5_residual"] = "Picks + residual (exploratory)"

    bounds = BOUNDS if any(col in frame for col in BOUNDS) else []
    if bounds and ("M6" not in frame or not set(bounds).issubset(frame.columns)):
        raise ValueError("Supply M6 with both interval bounds")
    for col in [*models, *bounds]:
        frame[col] = pd.to_numeric(frame[col])
        if not frame[col].between(0, 1).all():
            raise ValueError(f"Invalid probability in {col}")
    if bounds and (frame.M6_low > frame.M6_high).any():
        raise ValueError("Inverted M6 interval")
    frame = frame.sort_values(["date", "gameid"], ascending=False)
    rows = frame[["gameid", "league", "patch"]].copy()
    rows["date"] = frame.date.str[:10]
    rows["cutoff"] = frame.cutoff.str[:10]
    rows["blue"] = frame.blue_team
    rows["red"] = frame.red_team
    rows["win"] = frame.blue_win.astype(int)
    rows["picks"] = frame[SLOTS].to_numpy().tolist()
    # The explorer only shows five decimal places of loss. Keep the winner
    # unchanged even for a probability immediately below the decision threshold.
    probabilities = frame[list(models)]
    rounded = probabilities.round(9)
    rows["p"] = (
        rounded.mask((probabilities < 0.5) & (rounded == 0.5), 0.499999999).to_numpy().tolist()
    )
    if bounds:
        rows["interval"] = frame[bounds].round(9).to_numpy().tolist()
    return {"models": models, "games": rows.to_dict(orient="records")}


def build(source, output, team=None):
    if output.suffix.lower() != ".html" or output.resolve() in {
        path.resolve() for path in [source, team] if path
    }:
        raise ValueError("Choose a separate .html output file")
    data = json.dumps(load(source, team), separators=(",", ":"), allow_nan=False)
    # Keep arbitrary source text inert, including a closing script tag in a team name.
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(
        template.replace("__REPLAY__", data.replace("<", r"\u003c")), encoding="utf-8"
    )
    print(f"Wrote {output} ({output.stat().st_size / 1_000_000:.1f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Extended predictions file")
    parser.add_argument("--team", type=Path, help="Optional team predictions file")
    parser.add_argument("--output", type=Path, required=True, help="Destination HTML file")
    args = parser.parse_args()
    build(args.input, args.output, args.team)
