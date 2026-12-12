"""Score one draft with the fitted models. Input order within each team is irrelevant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit, logit

from src.forecast.bayes import logits
from src.forecast.interactions import Embedding
from src.forecast.models import Predictor

DEFAULT_MODEL = Path(__file__).parent / "reports" / "m0-m6" / "refit.json"


def predict(blue_picks, red_picks, model_path=DEFAULT_MODEL):
    return score(blue_picks, red_picks, model_path)[0]


def score(
    blue_picks, red_picks, model_path=DEFAULT_MODEL, *, teams=None, ratings=None, exploratory=False
):
    """Return Blue probabilities and, if available, the M6 equal-tail interval."""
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

    blue, red = sorted(canonical(blue_picks)), sorted(canonical(red_picks))
    probabilities = {
        model: Predictor(**fitted[model]).predict(blue, red) for model in ("M0", "M1", "M2")
    }

    if "embeddings" not in fitted:
        return probabilities, None
    vocab = fitted["vocabulary"]
    idx = np.array([[vocab.index(champ) for champ in blue + red]])
    x = csr_matrix(([1.0] * 5 + [-1.0] * 5, idx[0], [0, 10]), shape=(1, len(vocab)))
    for name in ("M3", "M4", "M5"):
        spec = fitted[name]
        model = Embedding.restore(fitted["embeddings"][spec["embedding"]])
        ally, counter = model.scores(x)
        eta = logit(probabilities[spec["base"]]) + spec["shrink"] * (ally[0] + counter[0])
        probabilities[name] = float(expit(eta))
    residual = (
        logit(probabilities["M5"])
        - logit(probabilities["M2"])
        - (x @ np.array(fitted["projection"]))[0]
    )
    if exploratory:
        probabilities["M5_residual"] = float(expit(logit(probabilities["M2"]) + residual))
    with np.load(model_path.with_name("posterior.npz")) as posterior:
        if vocab != posterior["vocab"].tolist():
            raise ValueError("Posterior and champion vocabulary differ")
        states = posterior["values"]
        draws = expit(logits(states.reshape(-1, states.shape[-1]).astype(float), idx))
    probabilities["M6"] = float(draws.mean())
    if teams:
        snapshot = json.loads((ratings or model_path.parent / "team" / "ratings.json").read_text())
        b, r = [team.strip().casefold() for team in teams]
        book = snapshot["ratings"]
        if b == r or b not in book or r not in book:
            raise ValueError("Supply two distinct team names from the rating snapshot")
        features = {
            "intercept": 1.0,
            "elo_gap": (book[b] - book[r]) / snapshot["scale"],
            "pick_logit": logit(probabilities["M2"]) - fitted["M2"]["intercept"],
            "interaction_logit": logit(probabilities["M5"]) - logit(probabilities["M2"]),
        }
        for name, weights in snapshot["coefficients"].items():
            probabilities[name] = float(expit(sum(features[k] * v for k, v in weights.items())))
        if exploratory:
            probabilities["team_residual"] = float(
                expit(logit(probabilities["team_picks"]) + residual)
            )
    return probabilities, np.quantile(draws, [0.025, 0.975])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blue", nargs=5, required=True)
    parser.add_argument("--red", nargs=5, required=True)
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL, help="Path to an alternative refit.json"
    )
    parser.add_argument(
        "--teams", nargs=2, metavar=("BLUE", "RED"), help="Also score the separate team controls"
    )
    parser.add_argument("--ratings", type=Path, help="Team control ratings.json snapshot")
    parser.add_argument(
        "--exploratory", action="store_true", help="Show post-hoc residual comparisons"
    )
    args = parser.parse_args()
    try:
        predictions, interval = score(
            args.blue,
            args.red,
            args.model,
            teams=args.teams,
            ratings=args.ratings,
            exploratory=args.exploratory,
        )
    except ValueError as exc:
        parser.error(str(exc))
    for name, p in predictions.items():
        print(f"{name}   Blue {p:.2%}   Red {1 - p:.2%}")
    if interval is not None:
        print(f"M6   95% credible interval for Blue {interval[0]:.2%} to {interval[1]:.2%}")
