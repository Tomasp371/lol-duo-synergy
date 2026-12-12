"""Check mixing on identifiable quantities and the actual forecast probabilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata


def _normalized(x):
    ranks = rankdata(x.reshape(-1, x.shape[-1]), axis=0)
    return ndtri((ranks - 0.375) / (len(ranks) + 0.25)).reshape(x.shape)


def _variance(x):
    n = x.shape[1]
    within = x.var(axis=1, ddof=1).mean(axis=0)
    pooled = (1 - 1 / n) * within + x.mean(axis=1).var(axis=0, ddof=1)
    return within, pooled


def _rhat(x):
    within, pooled = _variance(x)
    return np.sqrt(np.divide(pooled, within, out=np.full_like(within, np.inf), where=within > 0))


def mixing(values):
    """Maximum rank / folded split R-hat and bulk effective sample size per column.

    Bulk autocorrelations use the split-chain variance and Geyer's initial
    positive, monotone sequence of lag pairs. Cap sample size at total draws.
    """
    chains, draws, _ = values.shape
    if chains < 2 or draws < 8:
        raise ValueError("Mixing diagnostics need at least two chains of eight draws")
    n = draws // 2
    split = np.concatenate([values[:, :n], values[:, -n:]], axis=0)
    z = _normalized(split)
    folded = _normalized(abs(split - np.median(split, axis=(0, 1))))
    rhat = np.maximum(_rhat(z), _rhat(folded))
    within, pooled = _variance(z)
    transform = np.fft.rfft(z - z.mean(axis=1, keepdims=True), n=2 * n, axis=1)
    covariance = np.fft.irfft((abs(transform) ** 2).mean(axis=0), n=2 * n, axis=0)[:n] / n
    rho = 1 - (within - covariance) / np.maximum(pooled, 1e-15)
    rho[0] = 1
    pairs = rho[: 2 * (n // 2)].reshape(n // 2, 2, -1).sum(axis=1)
    tau = 2 * np.minimum.accumulate(pairs, axis=0).clip(min=0).sum(axis=0) - 1
    ess = 2 * chains * n / np.maximum(1, tau)
    return rhat, ess


def summarize_draws(pred, folder):
    """Align on game IDs, then evaluate posterior draws without using outcomes."""
    blocks, diagnostics = [], []
    for cutoff, group in list(pred.groupby("cutoff")) + [(None, None)]:
        key = cutoff.date().isoformat() if group is not None else "posterior"
        with np.load(folder / (key + ".npz")) as saved:
            monitors = saved["monitors"]
            rh, ess = mixing(monitors)
            row = {
                "week": key,
                "mean_acceptance": saved["acceptance"].mean(),
                "min_acceptance": saved["acceptance"].min(),
                "divergences": saved["divergences"].sum(),
                "global_max_rhat": rh.max(),
                "global_min_ess": ess.min(),
            }
            row.update(
                zip(
                    ("side", "strength_scale", "ally_scale", "counter_scale"),
                    monitors.mean(axis=(0, 1)),
                )
            )
            diagnostics.append(row)
            if group is None:
                continue
            if not np.array_equal(saved["games"], group.gameid.to_numpy()):
                raise ValueError(f"Game order mismatch in {key}")
            values = saved["values"]
            if not np.all(np.isfinite(values)) or values.shape[2] != len(group):
                raise ValueError(f"Invalid posterior predictions in {key}")
            rh, ess = mixing(values)
            row.update(forecast_max_rhat=rh.max(), forecast_min_ess=ess.min())
            lower, upper = np.quantile(values, [0.025, 0.975], axis=(0, 1))
            blocks.append(
                group.assign(
                    M6=values.mean(axis=(0, 1)),
                    M6_first_half=values[: len(values) // 2].mean(axis=(0, 1)),
                    M6_second_half=values[len(values) // 2 :].mean(axis=(0, 1)),
                    M6_low=lower,
                    M6_high=upper,
                    M6_rhat=rh,
                    M6_bulk_ess=ess,
                    M6_mcse=values.mean(axis=1).std(axis=0, ddof=1) / np.sqrt(values.shape[0]),
                )
            )
    return pd.concat(blocks, ignore_index=True), pd.DataFrame(diagnostics)
