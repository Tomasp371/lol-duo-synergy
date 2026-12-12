"""Rolling player experience, roster continuity and time-weighted matchup models."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .games import SLOTS
from .inventory import PLAYERS
from .models import encode, patch_ages
from .replay import windows

TEAMS = ["blue_team", "red_team"]


def side_gap(x):
    """Average Blue minus average Red."""
    n = x.shape[1] // 2
    return x[:, :n].mean(axis=1) - x[:, n:].mean(axis=1)


class History:
    """Cumulative counts through the last eligible series. Unknown IDs never match."""

    def __init__(self):
        self.career = Counter()
        self.comfort = Counter()
        self.pairs = Counter()
        self.lineups = Counter()
        self.last = {}

    def update(self, frame):
        for group, picks in [(PLAYERS[:5], SLOTS[:5]), (PLAYERS[5:], SLOTS[5:])]:
            # Update last-team assignments separately in chronological order.
            for row in frame[group + picks].itertuples(index=False, name=None):
                roster = tuple(sorted(p for p in row[:5] if p))
                self.career.update(roster)
                self.comfort.update((p, c) for p, c in zip(row[:5], row[5:]) if p)
                self.pairs.update(combinations(roster, 2))
                if len(roster) == 5:
                    self.lineups[roster] += 1
        for row in frame.sort_values(["date", "gameid"])[TEAMS + PLAYERS].itertuples(
            index=False, name=None
        ):
            for j, p in enumerate(row[2:]):
                if p:
                    self.last[p] = row[j // 5].casefold()

    def measure(self, frame):
        people = frame[PLAYERS].to_numpy()
        champs = frame[SLOTS].to_numpy()
        teams = frame[TEAMS].to_numpy()
        counts = np.array([[self.career[p] for p in row] for row in people])
        played = np.array(
            [[self.comfort[p, c] for p, c in zip(row, d)] for row, d in zip(people, champs)]
        )
        wrong = np.array(
            [
                [self.comfort[p, c] for p, c in zip(row, d)]
                for row, d in zip(people, np.roll(champs, 5, axis=1))
            ]
        )
        pair_counts = []
        lineup_counts = []
        changed = []
        for roster, names in zip(people, teams):
            groups = [tuple(sorted(roster[:5])), tuple(sorted(roster[5:]))]
            pair_counts.append(
                [self.pairs[pair] for side in groups for pair in combinations(side, 2)]
            )
            lineup_counts.append([self.lineups[side] for side in groups])
            changed.append(
                sum(
                    p in self.last and self.last[p] != names[j // 5].casefold()
                    for j, p in enumerate(roster)
                )
            )
        lineup_counts = np.array(lineup_counts)
        pair_counts = np.array(pair_counts)
        features = pd.DataFrame(
            {
                "gameid": frame.gameid.to_numpy(),
                "experience": side_gap(np.log1p(counts)),
                "comfort": side_gap(np.log1p(played)),
                "opposite_comfort": side_gap(np.log1p(wrong)),
                "shared_games": side_gap(np.log1p(pair_counts)),
                "roster_games": side_gap(np.log1p(lineup_counts)),
                "min_career": counts.min(axis=1),
                "min_comfort": played.min(axis=1),
                "new_to_pick": (played == 0).sum(axis=1),
                "min_teammate_games": pair_counts.min(axis=1),
                "blue_roster_games": lineup_counts[:, 0],
                "red_roster_games": lineup_counts[:, 1],
                "changed_teams": changed,
            }
        )
        valid = people != ""
        support = {
            "career": counts[valid],
            "champion": played[valid],
            "teammates": pair_counts[valid.all(axis=1)].ravel(),
            "lineup": lineup_counts[valid.all(axis=1)].ravel(),
        }
        return features, support


def signed(train, test, columns):
    """One signed column per identity seen in training. No shared unknown token."""
    a, b = (f[columns].to_numpy() for f in (train, test))
    if columns == TEAMS:
        a, b = (np.vectorize(str.casefold)(x.astype(str)) for x in (a, b))
    labels = pd.Index(pd.unique(a.ravel())).drop("", errors="ignore")

    def transform(arr):
        ids = labels.get_indexer(arr.ravel()).reshape(arr.shape)
        i, j = np.nonzero(ids >= 0)
        return csr_matrix(
            (np.where(j < len(columns) // 2, 1.0, -1.0), (i, ids[i, j])),
            shape=(len(arr), len(labels)),
        )

    return transform(a), transform(b)


def ridge(x, outcome, weight, *, gaussian=False):
    """Penalized Bradley–Terry or Gaussian rating model with a side intercept.

    The caller scales blocks by their prior standard deviation. Diagonal
    preconditioning improves convergence without changing the target objective.
    """
    z = hstack([np.ones((x.shape[0], 1)), x], format="csr")
    scale = 1 / np.sqrt(1 + (z.power(2).T @ weight) * (1 if gaussian else 0.25))

    def objective(u):
        beta = u * scale
        eta = z @ beta
        if gaussian:
            diff = eta - outcome
            loss = 0.5 * diff**2
        else:
            diff = expit(eta) - outcome
            loss = np.logaddexp(0, (1 - 2 * outcome) * eta)
        return weight @ loss + 0.5 * (beta @ beta), scale * (z.T @ (weight * diff) + beta)

    solution = minimize(
        objective,
        np.zeros(z.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-11, "maxiter": 250},
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.x * scale


@threadpool_limits.wrap(limits=1)
def strength(cutoff, train, test):
    team, tt = signed(train, test, TEAMS)
    person, pt = signed(train, test, PLAYERS)
    champ, vocab, _ = encode(train)
    ct, _, _ = encode(test, vocab)
    x = hstack([team * 0.45, person * 0.25], format="csr")
    xt = hstack([tt * 0.45, pt * 0.25], format="csr")
    y = train.blue_win.to_numpy(dtype=float)
    w = np.exp2(-(cutoff - train.end).dt.days.to_numpy() / 180)
    team_score = (tt * 0.45) @ ridge(team * 0.45, y, w)[1:]
    roster_score = xt @ ridge(x, y, w)[1:]
    gold = train.past_gold.to_numpy(dtype=float)
    good = np.isfinite(gold)
    lane = xt @ ridge(x[good], gold[good] / 2000, w[good], gaussian=True)[1:]
    # Conditional player–champion results, after adjusting for opponents,
    # players, side and the champions themselves. Never use test outcomes.
    joint = hstack([x, champ * 0.10], format="csr")
    beta = ridge(joint, y, w)
    err = y - expit(joint @ beta[1:] + beta[0])
    old = train[PLAYERS].to_numpy()
    data = pd.DataFrame(
        {
            "player": old.ravel(),
            "champion": train[SLOTS].to_numpy().ravel(),
            "residual": (err * w)[:, None].repeat(10, axis=1).ravel()
            * np.tile([1] * 5 + [-1] * 5, len(train)),
            "n": np.repeat(w, 10),
        }
    )
    cells = (
        data[data.player.ne("")]
        .groupby(["player", "champion"], sort=False)[["residual", "n"]]
        .sum()
    )
    index = pd.MultiIndex.from_arrays(
        [test[PLAYERS].to_numpy().ravel(), test[SLOTS].to_numpy().ravel()]
    )
    effects = (
        (cells.residual / (cells.n + 10)).reindex(index, fill_value=0).to_numpy().reshape(-1, 10)
    )
    patch_w = np.exp2(-patch_ages(train.patch.to_numpy(dtype=str)) / 8)
    adjusted = ridge(joint, y, patch_w)
    return pd.DataFrame(
        {
            "gameid": test.gameid.to_numpy(),
            "team_form": team_score,
            "lineup_form": roster_score,
            "gold_form": lane,
            "specialist": side_gap(effects) * 10,
            "adjusted_picks": (ct * 0.10) @ adjusted[-len(vocab) :],
        }
    )


def extract(games, start, stop, jobs):
    history = History()
    frames = []
    counts = []
    keep = TEAMS + PLAYERS + SLOTS + ["date", "end", "patch", "gameid", "blue_win", "past_gold"]

    def tasks():
        last = None
        for cutoff, train, test in windows(games, start, stop):
            history.update(train if last is None else train[train.end > last])
            last = train.end.max()
            observed, support = history.measure(test)
            frames.append(
                observed.assign(cutoff=cutoff, players_complete=test.players_complete.to_numpy())
            )
            counts.append(support)
            # A 3-year lookback bounds the rolling optimizer. Career counts above use all history.
            active = train.end.ge(cutoff - pd.Timedelta(days=1095))
            yield delayed(strength)(
                cutoff, train.loc[active, keep], test[["gameid", *TEAMS, *PLAYERS, *SLOTS]]
            )

    with parallel_config(backend="loky", inner_max_num_threads=1):
        fitted = Parallel(n_jobs=jobs, batch_size=1, verbose=5)(tasks())
    if not frames:
        raise ValueError("No games in this window")
    stats = []
    for key in counts[0]:
        n = np.concatenate([v[key] for v in counts])
        if n.size:
            stats.append(
                {
                    "history": key,
                    "observations": len(n),
                    "zero": int((n == 0).sum()),
                    "under_10": int((n < 10).sum()),
                    "median": float(np.median(n)),
                    "q25": float(np.quantile(n, 0.25)),
                    "q75": float(np.quantile(n, 0.75)),
                }
            )
    return pd.concat(frames, ignore_index=True).merge(
        pd.concat(fitted), on="gameid", validate="one_to_one"
    ), pd.DataFrame(stats)
