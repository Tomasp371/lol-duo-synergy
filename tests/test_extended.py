"""Check individual pair sums, time isolation and the joint Bayesian target."""

import json
from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime
from scipy.special import expit, logit

from predict_draft import score
from role_control import LIFTS, duo_gaps
from run_extended import report
from src.forecast.bayes import Posterior, compile_kernel, logits, replay_bayes, scales
from src.forecast.diagnostics import mixing
from src.forecast.extended import choose, components, predict, refit_extended
from src.forecast.games import SLOTS, group_series
from src.forecast.interactions import Embedding, factorize, pair_tables, rarity
from src.forecast.models import encode
from src.synergy import PAIR_MODES

PARAMS = {"m1_c": 0.01, "m2_c": 0.01, "half_life": 8}


def fixture():
    rng = np.random.default_rng(11)
    games = pd.DataFrame(
        [[f"pick{i}" for i in rng.choice(16, 10, replace=False)] for _ in range(65)], columns=SLOTS
    )
    games["gameid"] = "game" + games.index.astype(str)
    games["league"] = "LCK"
    games["date"] = pd.date_range("2024-11-01", periods=len(games), tz="UTC")
    games["blue_win"] = rng.integers(2, size=len(games))
    games["blue_team"] = "blue" + games.gameid
    games["red_team"] = "red"
    games["patch"] = np.where(games.index < 30, "14.1", "14.2")
    return group_series(games)


def pairs(blue, red, ally, counter):
    a = sum(ally[i, j] for i, j in combinations(blue, 2))
    r = sum(ally[i, j] for i, j in combinations(red, 2))
    return a - r, sum(counter[i, j] for i, j in product(blue, red))


def test_pair_counts_and_bilinear_symmetry():
    data = fixture()
    x, vocab, _ = encode(data)
    ally, counter = pair_tables(x, data.blue_win.to_numpy(), np.full(len(data), 0.52))
    np.testing.assert_allclose(ally, ally.T)
    np.testing.assert_allclose(counter, -counter.T)
    e = factorize(ally, counter)[4]
    a, c = e.scores(x)
    b, r = np.split(vocab.get_indexer(data.iloc[0][SLOTS]), 2)
    truth = pairs(b, r, e.vectors @ e.synergy @ e.vectors.T, e.vectors @ e.counters @ e.vectors.T)
    np.testing.assert_allclose([a[0], c[0]], truth, atol=1e-12)
    np.testing.assert_allclose(
        Embedding.restore(e.export()).scores(-x), -np.asarray([a, c]), atol=1e-12
    )
    unseen = data.iloc[:2].copy()
    unseen.loc[unseen.index[1], SLOTS[0]] = "new"
    xt, _, _ = encode(unseen, vocab)
    expected = min(
        (x[:, i].multiply(x[:, j]) > 0).sum() for side in (b, r) for i, j in combinations(side, 2)
    )
    assert rarity(x, xt).tolist() == [expected, 0]


def test_draft_does_not_use_roles_teams_or_outcomes():
    data = fixture()
    train, test = data.iloc[:-5], data.iloc[-5:].copy()
    a = components(test.start.min(), train, test, PARAMS)
    test["blue_win"] = 1 - test.blue_win
    test["blue_team"] = "another"
    test[SLOTS[:5]] = test[SLOTS[:5][::-1]]
    b = components(test.start.min(), train, test, PARAMS)
    settings, grid = choose(a)
    assert len(grid) == 30
    cols = ["M1", "M2", "M3", "M4", "M5", "M5_residual"]
    np.testing.assert_allclose(predict(a, settings)[cols], predict(b, settings)[cols])


@pytest.fixture(scope="module")
def library():
    with compile_kernel() as lib:
        yield lib


def test_posterior_matches_explicit_likelihood_and_gradient(library):
    rng = np.random.default_rng(7)
    picks = np.array([rng.permutation(10) for _ in range(12)])
    y = rng.integers(2, size=12)
    w = rng.uniform(0, 1, size=12)
    m = Posterior(library, 10, picks, y, w, threshold=0)
    q = rng.normal(size=m.size)
    beta, s, c = scales(q)
    e = q[14:-16].reshape(10, 4)
    a = q[-16:].reshape(4, 4)
    ally = s * e @ ((a + a.T) / 2) @ e.T
    counter = c * e @ ((a - a.T) / 2) @ e.T

    def eta(row):
        b, r = row[:5], row[5:]
        return q[0] / 2 + beta * (q[4 + b] - q[4 + r]).sum() + sum(pairs(b, r, ally, counter))

    direct = np.array([eta(row) for row in picks])
    np.testing.assert_allclose(direct, logits(q[None, :], picks)[0])
    np.testing.assert_allclose(logits(q[None, :], picks[:, ::-1])[0], q[0] - direct)
    target = -0.5 * q @ q - w @ np.logaddexp(0, (1 - 2 * y) * direct)
    assert m.evaluate(q) == pytest.approx(target)
    num = approx_fprime(q, m.evaluate, epsilon=1e-6)
    np.testing.assert_allclose(num, m.evaluate(q, True), atol=1e-5)
    cheap = Posterior(library, 10, picks, y, w, threshold=0.6)
    assert cheap.evaluate(q) == pytest.approx(target)
    assert not np.allclose(cheap.evaluate(q, True), num)
    with pytest.raises(ValueError):
        Posterior(library, 10, picks - 1, y, w)
    with pytest.raises(ValueError):
        Posterior(library, 10, picks, y + 2, w)


def test_diagnostics_detect_shifted_chain():
    x = np.random.default_rng(123).standard_normal((4, 512, 2))
    x[1, :, 1] += 4
    rh, ess = mixing(x)
    assert rh[0] < 1.01 < rh[1] and ess[1] < ess[0]


def test_full_replay_scoring_and_refit(tmp_path):
    games = fixture()
    start = pd.Timestamp("2025-01-01", tz="UTC")
    train = games[games.end < start - pd.Timedelta(days=1)]
    test = games[games.start >= start]
    dev = components(train.start.iloc[-10], train.iloc[:-12], train.iloc[-10:], PARAMS)
    settings, _ = choose(dev)
    pred = predict(components(start, train, test, PARAMS), settings)
    replay_bayes(games, start, PARAMS, tmp_path / "draws", warmup=10, draws=16, chains=2)
    out = report(pred, pd.Series(dtype=float), tmp_path)
    assert out.M6.between(0, 1).all() and (out.M6_low <= out.M6_high).all()
    path = tmp_path / "refit.json"
    path.write_text(json.dumps(refit_extended(games, PARAMS, settings)))
    b, r = np.split(test.iloc[0][SLOTS].to_numpy(), 2)
    p, bounds = score(b, r, path)
    assert set(p) == {f"M{i}" for i in range(7)}
    assert score(b[::-1], r[::-1], path)[0] == p
    assert bounds[0] < bounds[1]
    expected = predict(components(start, games, test, PARAMS), settings)
    for name in ("M3", "M4", "M5"):
        assert p[name] == pytest.approx(expected[name].iloc[0])
    snapshot = {
        "ratings": {"blue": 100, "red": 20},
        "scale": 400,
        "coefficients": {"team_picks": {"elo_gap": 1, "pick_logit": 1}},
    }
    book = tmp_path / "ratings.json"
    book.write_text(json.dumps(snapshot))
    more, _ = score(b, r, path, teams=["Blue", "Red"], ratings=book, exploratory=True)
    assert more["M5_residual"] == pytest.approx(expected.M5_residual.iloc[0])
    assert more["team_picks"] == pytest.approx(
        expit(0.2 + logit(p["M2"]) - expected.M2_intercept.iloc[0])
    )


def test_gap_excludes_missing_and_counts_both_sides():
    frame = pd.DataFrame({"series": [1, 1, 2, 3], "blue_win": [1, 0, 0, 1]})
    for mode in PAIR_MODES:
        for side in ("Blue", "Red"):
            frame[f"{side}_{mode}_missing"] = [0, 0, 0, 1]
    for name in LIFTS:
        frame[name] = [0.01, -0.01, 0.01, 0.01]
    gap = duo_gaps(frame, draws=100)
    assert gap.iloc[0].games == 3
    assert gap.iloc[0].wins == 2


def test_sampler_recovers_a_known_advantage_after_swapping_sides(library):
    """A controlled 70/30 matchup with each side winning equally often overall."""
    from src.forecast.bayes import sample

    first = np.arange(10)
    reverse = np.roll(first, 5)
    picks = np.repeat([first, reverse], 100, axis=0)
    target = np.r_[np.arange(100) < 70, np.arange(100) < 30]
    model = Posterior(library, 10, picks, target, np.ones(200))
    states, acceptance, divergences = sample(model, 101, 48, 160)
    p = expit(logits(states, np.array([first, reverse]))).mean(axis=0)
    assert 0.55 < p[0] < 0.8 and 0.2 < p[1] < 0.45
    assert p.sum() == pytest.approx(1, abs=0.05)
    assert acceptance > 0.5 and divergences == 0
