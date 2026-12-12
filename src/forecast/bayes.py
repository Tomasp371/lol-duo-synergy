"""M6. Joint, non-centered Bayesian champion strengths, embeddings and interactions."""

from __future__ import annotations

import ctypes
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit

from .games import SLOTS

D = 4


@contextmanager
def compile_kernel():
    """Build once per replay. No third-party sampler or persistent binary."""
    with TemporaryDirectory() as folder:
        library = Path(folder) / "joint.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                "-march=native",
                str(Path(__file__).with_name("joint.cpp")),
                "-o",
                str(library),
            ],
            check=True,
        )
        yield str(library)


class Posterior:
    def __init__(self, library, n, picks, y, weights, threshold=0.02):
        self.n = n
        self.size = 4 + n * (D + 1) + D * D
        if picks.shape != (len(y), 10) or weights.shape != (len(y),) or y.ndim != 1:
            raise ValueError("Expected ten picks and one outcome and weight per game")
        if not np.issubdtype(picks.dtype, np.integer) or picks.min() < 0 or picks.max() >= n:
            raise ValueError("Champion index outside training vocabulary")
        if not np.isin(y, [0, 1]).all() or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Expected binary outcomes and finite nonnegative weights")
        order = np.argsort(-weights)
        self.picks = np.ascontiguousarray(picks[order], dtype=np.int32)
        self.y = np.ascontiguousarray(y[order], dtype=np.float64)
        self.weights = np.ascontiguousarray(weights[order], dtype=np.float64)
        self.active = int((weights >= threshold).sum())
        self.kernel = ctypes.CDLL(library).posterior
        vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
        index = np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags="C_CONTIGUOUS")
        self.kernel.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            index,
            vector,
            vector,
            vector,
            vector,
            ctypes.c_int,
        ]
        self.kernel.restype = ctypes.c_double
        counts = np.bincount(self.picks.ravel(), weights=np.repeat(self.weights, 10), minlength=n)
        mass = np.ones(self.size)
        mass[0] += weights.sum() / 16
        mass[1] = 12
        mass[2:4] = 2.5
        mass[4 : 4 + n] += counts * 0.0025
        mass[-D * D :] = 2
        self.step = 1 / np.sqrt(mass)

    def evaluate(self, q, derivative=False):
        if q.shape != (self.size,):
            raise ValueError("Incorrect size for posterior state")
        grad = np.empty_like(q)
        rows = self.active if derivative else len(self.y)
        value = self.kernel(
            self.n, rows, self.picks, self.y, self.weights, q, grad, int(derivative)
        )
        return grad if derivative else value


def sample(model, seed, warmup, draws, step_size=0.19):
    """Hamiltonian Monte Carlo with reversible, volume-preserving surrogate proposals.

    Leapfrog uses the most recent high-weight observations. Metropolis acceptance
    uses *all* history and the exact log density, correcting the cheap force.
    """
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(model.size)
    q[:4] = 0
    logp = model.evaluate(q)
    grad = model.evaluate(q, True)
    states = np.empty((draws, model.size))
    accepted = divergences = 0
    for i in range(warmup + draws):
        steps = rng.integers(6, 12)
        eps = step_size * model.step * rng.uniform(0.85, 1.15)
        momentum = rng.standard_normal(model.size)
        old_energy = 0.5 * (momentum @ momentum) - logp
        trial = q.copy()
        momentum += 0.5 * eps * grad
        for j in range(steps):
            trial += eps * momentum
            force = model.evaluate(trial, True)
            momentum += (0.5 if j == steps - 1 else 1.0) * eps * force
        proposed = model.evaluate(trial)
        error = (0.5 * (momentum @ momentum) - proposed) - old_energy
        if np.isfinite(error) and np.log(rng.random()) < -error:
            q, logp, grad = trial, proposed, force
            accepted += int(i >= warmup)
        if i >= warmup:
            divergences += int(not np.isfinite(error) or abs(error) > 100)
            states[i - warmup] = q
    return states, accepted / draws, divergences


def pick_indices(frame, vocab):
    return vocab.get_indexer(frame[SLOTS].to_numpy().ravel()).reshape(-1, 10)


def scales(q):
    return expit(q[..., 1:4] * [0.65, 1.0, 1.0]) * [0.2, 0.014, 0.014]


def logits(states, picks, seed=371):
    """Compute probabilities' logits for every draw. Negative codes are new champions."""
    n = (states.shape[1] - 4 - D * D) // (D + 1)
    scale = scales(states)
    strength = states[:, 4 : 4 + n]
    e = states[:, 4 + n : -D * D].reshape(len(states), n, D)
    a = states[:, -D * D :].reshape(-1, D, D)
    w = (
        scale[:, 1, None, None] * (a + a.transpose(0, 2, 1))
        + scale[:, 2, None, None] * (a - a.transpose(0, 2, 1))
    ) / 2
    unknown = max(0, -int(picks.min()))
    if unknown:
        rng = np.random.default_rng(seed)
        strength = np.column_stack((strength, rng.normal(size=(len(states), unknown))))
        e = np.concatenate([e, rng.normal(size=(len(states), unknown, D))], axis=1)
    linear = scale[:, 0, None] * strength - 0.5 * ((e @ w) * e).sum(axis=2)
    result = np.empty((len(states), len(picks)))
    for i in range(0, len(picks), 64):
        b, r = picks[i : i + 64, :5], picks[i : i + 64, 5:]
        blue, red = e[:, b].sum(axis=2), e[:, r].sum(axis=2)
        result[:, i : i + 64] = (
            0.5 * states[:, 0, None]
            + (linear[:, b] - linear[:, r]).sum(axis=2)
            + 0.5 * (((blue - red) @ w) * (blue + red)).sum(axis=2)
        )
    return result


def fit_week(library, train, test, params, seed, warmup, draws, chains, output):
    """Each fold has independent chains, trained from scratch on eligible games only."""
    from .models import patch_ages

    vocab = pd.Index(pd.unique(train[SLOTS].to_numpy().ravel())).sort_values()
    weights = np.exp2(-patch_ages(train.patch.to_numpy(dtype=str)) / params["half_life"])
    model = Posterior(
        library, len(vocab), pick_indices(train, vocab), train.blue_win.to_numpy(), weights
    )
    predictions, monitors, rates, divergences = [], [], [], []
    if test is not None:
        idx = pick_indices(test, vocab)
        missing = idx < 0
        if missing.any():
            # New picks share prior draws within the week but remain distinct.
            idx[missing] = -1 - np.unique(test[SLOTS].to_numpy()[missing], return_inverse=True)[1]
    for stream in np.random.SeedSequence(seed).spawn(chains):
        state_seed, prediction_seed = stream.spawn(2)
        states, rate, div = sample(model, state_seed, warmup, draws)
        rates.append(rate)
        divergences.append(div)
        monitors.append(np.column_stack([0.5 * states[:, 0], scales(states)]))
        if test is not None:
            predictions.append(expit(logits(states, idx, prediction_seed)))
        else:
            predictions.append(states.astype(np.float32))
    np.savez_compressed(
        output,
        values=np.array(predictions),
        monitors=np.array(monitors),
        acceptance=rates,
        divergences=divergences,
        vocab=vocab.to_numpy(dtype=str),
        games=[] if test is None else test.gameid.to_numpy(dtype=str),
    )
    return str(output)


def replay_bayes(games, start, params, output, jobs=1, seed=371, warmup=96, draws=384, chains=4):
    """Write one compressed draw file per score week, plus a separate future refit."""
    from joblib import Parallel, delayed, parallel_config

    from .replay import windows

    stop = games.start.max() + pd.Timedelta(days=1)
    output.mkdir(parents=True, exist_ok=False)
    folds = windows(games, start, stop)
    with compile_kernel() as library, parallel_config(backend="loky", inner_max_num_threads=1):

        def tasks():
            for cutoff, train, test in folds:
                key = cutoff.date().isoformat()
                yield delayed(fit_week)(
                    library,
                    train,
                    test,
                    params,
                    [seed, cutoff.toordinal()],
                    warmup,
                    draws,
                    chains,
                    output / f"{key}.npz",
                )
            yield delayed(fit_week)(
                library,
                games,
                None,
                params,
                [seed, 0],
                warmup,
                draws,
                chains,
                output / "posterior.npz",
            )

        Parallel(n_jobs=jobs, verbose=10, batch_size=1)(tasks())
