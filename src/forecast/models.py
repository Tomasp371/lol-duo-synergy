"""M0 through M2. All predictions are probabilities for Blue to win."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from .games import SLOTS, patch_key

# C is the inverse ridge penalty for the sum of (weighted) log losses.
PENALTIES = (0.0001, 0.001, 0.01, 0.1, 1.0)
HALF_LIVES = (2, 4, 8)


def patch_ages(patches: np.ndarray) -> np.ndarray:
    """Training history only. Count skipped minor numbers, then step across seasons."""
    versions, codes = np.unique(patches, return_inverse=True)
    rank = np.zeros(len(versions), dtype=int)
    total = 0
    previous = None
    for j in sorted(range(len(versions)), key=lambda i: patch_key(versions[i])):
        key = patch_key(versions[j])
        if previous is not None:
            total += key[1] - previous[1] if key[0] == previous[0] else 1
        rank[j] = total
        previous = key
    return total - rank[codes]


def encode(games, vocab=None):
    """Learn columns from training picks. Unseen champions have zero effect."""
    picks = games[SLOTS].to_numpy(dtype=object)
    if vocab is None:
        vocab = pd.Index(pd.unique(picks.ravel())).sort_values()
    indices = vocab.get_indexer(picks.ravel()).reshape(picks.shape)
    known = indices >= 0
    row, col = np.nonzero(known)
    x = csr_matrix(
        (np.where(col < 5, 1.0, -1.0), (row, indices[known])), shape=(len(picks), len(vocab))
    )
    return x, vocab, (~known).sum(axis=1)


@dataclass
class Predictor:
    intercept: float
    effects: dict[str, float]

    def predict(self, blue_picks, red_picks):
        blue, red = tuple(blue_picks), tuple(red_picks)
        if len(blue) != 5 or len(red) != 5 or len(set(blue + red)) != 10:
            raise ValueError("Expected two teams with five distinct champions each")

        def strength(lineup):
            return sum(self.effects.get(c, 0.0) for c in sorted(lineup))

        return float(expit(self.intercept + strength(blue) - strength(red)))


def fit(x, y, penalty_c, weights=None):
    model = LogisticRegression(C=penalty_c, solver="newton-cholesky", tol=1e-8, max_iter=300)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y, sample_weight=weights)
    return model


def coefficients(model, vocab) -> Predictor:
    return Predictor(float(model.intercept_[0]), dict(zip(vocab.tolist(), model.coef_[0].tolist())))
