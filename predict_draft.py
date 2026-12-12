"""Score one draft with the fitted models. Input order within each team is irrelevant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.forecast.models import Predictor

DEFAULT_MODEL = Path(__file__).parent / "reports" / "m0-m2" / "refit.json"


def predict(blue_picks, red_picks, model_path=DEFAULT_MODEL):
    fitted = json.loads(model_path.read_text(encoding="utf-8"))
    names = {champ.casefold(): champ for champ in fitted["M1"]["effects"]}

    def canonical(picks):
        result = []
        for name in picks:
            key = name.strip().casefold()
            if key not in names:
                raise ValueError(
                    f"Unknown champion {name!r}. Check the spelling or refit with newer games."
                )
            result.append(names[key])
        return result

    blue, red = canonical(blue_picks), canonical(red_picks)
    return {model: Predictor(**fitted[model]).predict(blue, red) for model in ("M0", "M1", "M2")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blue", nargs=5, required=True)
    parser.add_argument("--red", nargs=5, required=True)
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL, help="Path to an alternative refit.json"
    )
    args = parser.parse_args()
    try:
        predictions = predict(args.blue, args.red, args.model)
    except ValueError as exc:
        parser.error(str(exc))
    for name, p in predictions.items():
        print(f"{name}   Blue {p:.2%}   Red {1 - p:.2%}")
