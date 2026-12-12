"""Past-only spectral champion embeddings for ally and opponent interactions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import hstack

# One regularized Newton step per pair on residuals from the strength model.
# Precision 25 corresponds to a prior standard deviation of 0.2 log odds.
PRECISION = 25.0
RANKS = (2, 4)
SHRINK = (0.05, 0.125, 0.25, 0.5, 1.0)


def sides(x):
    return (x > 0).astype(float), (x < 0).astype(float)


def pair_tables(x, y, p, weights=1.0):
    """Return symmetric ally and antisymmetric counter logit adjustments."""
    z = hstack(sides(x), format="csr")
    n = x.shape[1]

    def blocks(values):
        table = (z.T @ z.multiply(values[:, None]).tocsr()).toarray()
        return table[:n, :n], table[n:, n:], table[:n, n:]

    blue, red, across = blocks(weights * (y - p))
    b_info, r_info, c_info = blocks(weights * p * (1 - p))
    ally = (blue - red) / (PRECISION + b_info + r_info)
    np.fill_diagonal(ally, 0)
    counter = (across - across.T) / (PRECISION + c_info + c_info.T)
    return ally, counter


@dataclass
class Embedding:
    vectors: np.ndarray
    synergy: np.ndarray
    counters: np.ndarray

    def scores(self, x):
        """Sum each allied pair once (exclude self) and all cross-team pairs."""
        blue, red = sides(x)
        b, r = blue @ self.vectors, red @ self.vectors

        def product(left, matrix, right):
            return ((left @ matrix) * right).sum(axis=1)

        self_scores = product(self.vectors, self.synergy, self.vectors)
        allies = product(b, self.synergy, b) - product(r, self.synergy, r) - x @ self_scores
        return allies / 2, product(b, self.counters, r)

    def export(self):
        return {name: value.tolist() for name, value in vars(self).items()}

    @classmethod
    def restore(cls, obj):
        return cls(**{k: np.asarray(v) for k, v in obj.items()})


def factorize(ally, counter, ranks=RANKS):
    """Share the leading left singular subspace of [ally | counter]."""
    _, vectors = np.linalg.eigh(ally @ ally.T + counter @ counter.T)
    result = {}
    for rank in ranks:
        e = vectors[:, -rank:]
        result[rank] = Embedding(e, e.T @ ally @ e, e.T @ counter @ e)
    return result


def learn(x, y, ages, models, params):
    """Static history for M3/M4, patch-weighted deviations for M5."""
    weights = np.exp2(-ages / params["half_life"])
    static = pair_tables(x, y, models["M1"].predict_proba(x)[:, 1])
    recent = pair_tables(x, y, models["M2"].predict_proba(x)[:, 1], weights)
    # Pool the short history toward the long-run estimate before projecting.
    dynamic = tuple((a + b) / 2 for a, b in zip(static, recent))
    return {"static": factorize(*static), "dynamic": factorize(*dynamic)}


def rarity(x, xt):
    """Least-supported allied pair in each draft. An unknown pick has zero history."""
    b, r = sides(x)
    history = (b.T @ b + r.T @ r).toarray()
    support = []
    for side in sides(xt):
        # Add a zero sentinel so a new champion has no prior pair appearances.
        indices = np.full((xt.shape[0], 5), -1, dtype=int)
        row, col = side.nonzero()
        indices[row, np.arange(len(row)) - np.repeat(side.indptr[:-1], np.diff(side.indptr))] = col
        i, j = np.triu_indices(5, 1)
        support.append(np.pad(history, (0, 1))[indices[:, i], indices[:, j]].min(axis=1))
    return np.minimum(*support).astype(int)


def additive_projection(embedding, x, weights):
    """Fit the portion of a pair adjustment reproducible by individual champions.

    Post-hoc diagnostic. This regression uses the same training rows as the
    embedding. A small ridge stabilizes the null direction of the signed design.
    """
    target = np.add(*embedding.scores(x))
    gram = (x.T @ x.multiply(weights[:, None]).tocsr()).toarray()
    return np.linalg.solve(gram + 0.01 * np.eye(x.shape[1]), x.T @ (weights * target))
