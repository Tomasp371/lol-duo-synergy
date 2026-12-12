"""No current outcomes or statistics can enter pre-game forecasts."""

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from export_analysis import COLUMNS, LINEUP, organized, ranked
from ranked_sample import ROLES, SOURCE, prepare
from run_lineups import FULL, SPECS, estimate
from src.forecast.games import SLOTS
from src.forecast.inventory import PLAYERS
from src.forecast.lineups import History, extract, ridge, signed

DAY = pd.Timedelta(days=1)
START = pd.Timestamp("2025-01-01", tz="UTC")


def games():
    rows = []
    for n in range(14):
        day = START + (n - 10) * DAY
        rows.append(
            {
                "gameid": str(n),
                "series": str(n),
                "start": day,
                "date": day,
                "end": day,
                "blue_win": n % 2,
                "blue_team": "A",
                "red_team": "B",
                "players_complete": True,
                "patch": "14.10",
                "past_gold": 100 * n,
                **{col: f"p{i}" for i, col in enumerate(PLAYERS)},
                **{col: f"c{(i + n) % 12}" for i, col in enumerate(SLOTS)},
            }
        )
    return pd.DataFrame(rows)


def test_history_counts_swaps_and_ignores_unknowns():
    g = games()
    hist = History()
    hist.update(g.iloc[:4])
    original = g.iloc[[0]].copy()
    check, support = hist.measure(original)
    assert check.min_career.item() == 4
    assert check.min_comfort.item() == 1
    assert check.blue_roster_games.item() == 4
    assert np.all(support["teammates"] == 4)
    original[PLAYERS] = original[PLAYERS[5:] + PLAYERS[:5]]
    check, _ = hist.measure(original)
    assert check.changed_teams.item() == 10
    original[PLAYERS[0]] = ""
    hist.update(original)
    assert "" not in hist.career
    assert all("" not in key for key in hist.pairs)
    assert hist.measure(original)[0].blue_roster_games.item() == 0
    _, test = signed(g, original, PLAYERS)
    assert test.nnz == 9


def test_same_week_and_embargo_have_no_effect():
    g = games()
    g.loc[3, "end"] = START - DAY
    first, _ = extract(g, START, START + 7 * DAY, 1)
    assert first.min_career.eq(8).all()
    embargoed = g.end >= START - DAY
    g.loc[embargoed, "blue_win"] = 1 - g.loc[embargoed, "blue_win"]
    g.loc[embargoed, "past_gold"] = -100000
    second, _ = extract(g, START, START + 7 * DAY, 1)
    pd.testing.assert_frame_equal(first, second)


def test_gaussian_rating_matches_closed_form():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 4))
    y, w = rng.normal(size=50), rng.random(50)
    z = np.column_stack([np.ones(50), x])
    expected = np.linalg.solve(z.T @ (z * w[:, None]) + np.eye(5), z.T @ (w * y))
    np.testing.assert_allclose(ridge(csr_matrix(x), y, w, gaussian=True), expected, atol=2e-5)


def test_incomplete_identity_fallback_and_calibration_isolation():
    rng = np.random.default_rng(123)
    z = pd.DataFrame(rng.normal(size=(120, len(FULL))), columns=FULL)
    z = z.assign(
        blue_win=rng.integers(2, size=len(z)),
        series=z.index.astype(str),
        players_complete=True,
        end=START - 3 * DAY,
        cutoff=START,
        opposite_comfort=0.0,
        adjusted_picks=0.0,
    )
    dev, test = z.iloc[:100], z.iloc[100:].copy()
    test.loc[100, "players_complete"] = False
    a, _ = estimate(dev, test)
    assert a.loc[100, "no_picks"] == a.loc[100, "team"]
    for col in SPECS:
        assert a.loc[100, col] == a.loc[100, "team_picks"]
    test["blue_win"] = 1 - test.blue_win
    b, _ = estimate(dev, test)
    pd.testing.assert_frame_equal(a[list(SPECS)], b[list(SPECS)])
    with pytest.raises(ValueError, match="boundary"):
        estimate(dev.assign(end=START - DAY), test)


def sample_game():
    match = pd.DataFrame(
        [
            {
                "matchId": "KR_1",
                "gameVersion": "15.10.12",
                "gameStartTimestamp": 1736000000000,
                "gameEndTimestamp": 1736001500000,
                "gameDuration": 1500,
                "endOfGameResult": "GameComplete",
                "winner_team_id": 200,
            }
        ]
    )
    players = pd.DataFrame(
        [
            {
                "matchId": "KR_1",
                "teamId": t,
                "championName": f"champ{t}_{role}",
                "teamPosition": role,
                "win": t == 200,
                "gameEndedInEarlySurrender": False,
            }
            for t in (100, 200)
            for role in ROLES
        ]
    )
    return match, players


def test_ranked_roles_patch_winner_and_source_separation(tmp_path):
    m, p = sample_game()
    p.loc[0, "championName"] = "MonkeyKing"
    good, bad = prepare(m, p)
    assert bad.empty
    assert good.Blue_top.item() == "Wukong" and good.red_team.item() == ""
    assert good.blue_win.item() == 0 and good.patch.item() == "15.10"
    assert not good.rank_verified.item() and not good.queue_verified.item()
    path = tmp_path / "input.csv"
    good.assign(winner="Red", sample="replay", cutoff="2025-01-01", M2=".50").to_csv(
        path, index=False
    )
    file = ranked(path)
    assert file.columns.tolist() == COLUMNS
    assert file[LINEUP].eq("").all().all()
    assert file.source.item() == SOURCE
    with pytest.raises(ValueError, match="organized"):
        organized(path, path)
    good.assign(winner="Red", source="other").to_csv(path, index=False)
    with pytest.raises(ValueError, match="Unexpected"):
        ranked(path)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("gameEndedInEarlySurrender", True, "early_end"),
        ("win", True, "winner_conflict"),
        ("teamPosition", "", "incomplete_roles"),
    ],
)
def test_ranked_exclusions(field, value, reason):
    m, p = sample_game()
    p.loc[0, field] = value
    # Keep one good game in the file.
    copy = p.assign(matchId="KR_2")
    copy.loc[0, field] = sample_game()[1].loc[0, field]
    good, bad = prepare(
        pd.concat([m, m.assign(matchId="KR_2")]), pd.concat([p, copy], ignore_index=True)
    )
    assert good.gameid.tolist() == ["KR_2"] and bad["KR_1"] == reason
