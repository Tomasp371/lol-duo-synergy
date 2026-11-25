"""Unit and smoke tests for cleaning, synergy math, visualization, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from run_analysis import run_pipeline
from src.clean import clean_match_data
from src.synergy import compute_synergy
from src.visualize import plot_lift_scatter, plot_synergy_heatmap, plot_wr_scatter


def _make_game_rows(
    gameid: str,
    blue_bot: str,
    blue_sup: str,
    red_bot: str,
    red_sup: str,
    blue_win: int = 1,
    league: str = "LCK",
    gamelength: int = 1800,
    datacompleteness: str = "complete",
    gd15_blue: tuple[float | None, float | None] = (200.0, 100.0),
    gd15_red: tuple[float | None, float | None] = (-200.0, -100.0),
    include_team_rows: bool = False,
) -> list[dict]:
    """Build synthetic player (and optional team) rows for a single match."""
    red_win = 1 - blue_win
    rows = [
        {
            "gameid": gameid,
            "league": league,
            "patch": "15.01",
            "side": "Blue",
            "position": "bot",
            "champion": blue_bot,
            "result": blue_win,
            "gamelength": gamelength,
            "datacompleteness": datacompleteness,
            "golddiffat15": gd15_blue[0],
        },
        {
            "gameid": gameid,
            "league": league,
            "patch": "15.01",
            "side": "Blue",
            "position": "sup",
            "champion": blue_sup,
            "result": blue_win,
            "gamelength": gamelength,
            "datacompleteness": datacompleteness,
            "golddiffat15": gd15_blue[1],
        },
        {
            "gameid": gameid,
            "league": league,
            "patch": "15.01",
            "side": "Red",
            "position": "bot",
            "champion": red_bot,
            "result": red_win,
            "gamelength": gamelength,
            "datacompleteness": datacompleteness,
            "golddiffat15": gd15_red[0],
        },
        {
            "gameid": gameid,
            "league": league,
            "patch": "15.01",
            "side": "Red",
            "position": "sup",
            "champion": red_sup,
            "result": red_win,
            "gamelength": gamelength,
            "datacompleteness": datacompleteness,
            "golddiffat15": gd15_red[1],
        },
    ]
    if include_team_rows:
        for side, win in (("Blue", blue_win), ("Red", red_win)):
            rows.append(
                {
                    "gameid": gameid,
                    "league": league,
                    "patch": "15.01",
                    "side": side,
                    "position": "team",
                    "champion": None,
                    "result": win,
                    "gamelength": gamelength,
                    "datacompleteness": datacompleteness,
                    "golddiffat15": 0.0,
                }
            )
    return rows


def test_drops_team_rows_and_remakes() -> None:
    rows = _make_game_rows("G1", "Jinx", "Thresh", "Kai'Sa", "Nautilus", include_team_rows=True)
    rows += _make_game_rows("G2_REMAKE", "Jinx", "Thresh", "Kai'Sa", "Nautilus", gamelength=210, include_team_rows=True)
    df = pd.DataFrame(rows)

    cleaned, audit = clean_match_data(df)

    assert audit["raw_rows"] == 12
    assert audit["dropped_team_rows"] == 4
    assert audit["dropped_remake_rows"] == 4
    assert audit["clean_rows"] == 4
    assert audit["unique_games"] == 1
    assert set(cleaned["gameid"]) == {"G1"}


def test_detects_corrupt_duplicate_role_rows() -> None:
    rows = _make_game_rows("GOOD_1", "Jinx", "Thresh", "Kai'Sa", "Nautilus")
    corrupt = _make_game_rows("CORRUPT_1", "Ashe", "Lulu", "Ezreal", "Karma")
    # Duplicate Blue bot in CORRUPT_1
    corrupt.append(dict(corrupt[0], champion="Caitlyn"))
    df = pd.DataFrame(rows + corrupt)

    cleaned, audit = clean_match_data(df)

    assert audit["dropped_corrupt_gameids"] == 1
    assert audit["dropped_corrupt_rows"] == 5
    assert set(cleaned["gameid"]) == {"GOOD_1"}


def test_exact_synergy_lift_math() -> None:
    # 6 matches = 12 team-games:
    # - Jinx + Thresh: 2W / 2G (100% actual WR)
    # - Jinx baseline: 2W / 4G = 0.50; Thresh baseline: 2W / 4G = 0.50
    # - Expected WR = 0.50 + 0.50 - 0.50 = 0.50
    # - Raw Lift = +0.50; Smoothed Lift (k=2) = (2/4)*0.50 = +0.25
    # - Pick Rate = (2 / 12 team-games) * 100 = 16.6667%
    rows = []
    rows += _make_game_rows("G1", "Jinx", "Thresh", "Kai'Sa", "Nautilus", blue_win=1)
    rows += _make_game_rows("G2", "Jinx", "Thresh", "Kai'Sa", "Nautilus", blue_win=1)
    rows += _make_game_rows("G3", "Jinx", "Lulu", "Ezreal", "Karma", blue_win=0)
    rows += _make_game_rows("G4", "Jinx", "Lulu", "Caitlyn", "Karma", blue_win=0)
    rows += _make_game_rows("G5", "Ashe", "Karma", "Ezreal", "Thresh", blue_win=1)
    rows += _make_game_rows("G6", "Ashe", "Karma", "Caitlyn", "Thresh", blue_win=1)

    cleaned, _ = clean_match_data(pd.DataFrame(rows))
    res = compute_synergy(cleaned, pair_mode="bot_sup", min_champ_games=4, min_duo_games=2, shrinkage_k=2.0)

    jinx_thresh = res.loc[res["duo"] == "Jinx + Thresh"].iloc[0]
    assert jinx_thresh["baseline_wr_a"] == pytest.approx(0.50)
    assert jinx_thresh["baseline_wr_b"] == pytest.approx(0.50)
    assert jinx_thresh["expected_wr"] == pytest.approx(0.50)
    assert jinx_thresh["actual_wr"] == pytest.approx(1.00)
    assert jinx_thresh["raw_lift"] == pytest.approx(0.50)
    assert jinx_thresh["smoothed_lift"] == pytest.approx(0.25)
    assert jinx_thresh["pick_rate"] == pytest.approx((2.0 / 12.0) * 100.0)


def test_thresholds_filter_small_samples() -> None:
    rows = []
    for i in range(4):
        rows += _make_game_rows(f"A{i}", "Jinx", "Thresh", "Kai'Sa", "Nautilus", blue_win=1)
    rows += _make_game_rows("B1", "Ashe", "Lulu", "Ezreal", "Karma", blue_win=1)

    cleaned, _ = clean_match_data(pd.DataFrame(rows))
    res = compute_synergy(cleaned, pair_mode="bot_sup", min_champ_games=4, min_duo_games=4, shrinkage_k=20.0)

    assert set(res["duo"]) == {"Jinx + Thresh", "Kai'Sa + Nautilus"}


def test_bayesian_shrinkage_penalizes_small_n() -> None:
    # Duo A: 15 wins / 15 games; Duo B: 100 wins / 100 games.
    # Add enough losses for those champions with other partners so baselines stay equal (~50%).
    rows = []
    for i in range(15):
        rows += _make_game_rows(f"SMALL_W_{i}", "Jinx", "Thresh", "FillerA", "FillerSupA", blue_win=1)
        rows += _make_game_rows(f"SMALL_L1_{i}", "Jinx", "OtherSup", "FillerB", "FillerSupB", blue_win=0)
        rows += _make_game_rows(f"SMALL_L2_{i}", "OtherBot", "Thresh", "FillerC", "FillerSupC", blue_win=0)

    for i in range(100):
        rows += _make_game_rows(f"BIG_W_{i}", "Kai'Sa", "Nautilus", "FillerA", "FillerSupA", blue_win=1)
        rows += _make_game_rows(f"BIG_L1_{i}", "Kai'Sa", "OtherSup", "FillerB", "FillerSupB", blue_win=0)
        rows += _make_game_rows(f"BIG_L2_{i}", "OtherBot", "Nautilus", "FillerC", "FillerSupC", blue_win=0)

    cleaned, _ = clean_match_data(pd.DataFrame(rows))
    res = compute_synergy(cleaned, pair_mode="bot_sup", min_champ_games=20, min_duo_games=15, shrinkage_k=20.0)

    small_row = res.loc[res["duo"] == "Jinx + Thresh"].iloc[0]
    big_row = res.loc[res["duo"] == "Kai'Sa + Nautilus"].iloc[0]

    assert small_row["raw_lift"] == pytest.approx(big_row["raw_lift"])
    assert big_row["smoothed_lift"] > small_row["smoothed_lift"]
    assert res.iloc[0]["duo"] == "Kai'Sa + Nautilus"


def test_handles_missing_gd15_gracefully() -> None:
    rows = []
    rows += _make_game_rows("G1", "Jinx", "Thresh", "Kai'Sa", "Nautilus", gd15_blue=(300.0, 200.0))
    rows += _make_game_rows("G2", "Jinx", "Thresh", "Kai'Sa", "Nautilus", gd15_blue=(None, 150.0))

    cleaned, _ = clean_match_data(pd.DataFrame(rows))
    res = compute_synergy(cleaned, pair_mode="bot_sup", min_champ_games=2, min_duo_games=2, shrinkage_k=5.0)

    jinx_thresh = res.loc[res["duo"] == "Jinx + Thresh"].iloc[0]
    assert jinx_thresh["gd15_coverage"] == pytest.approx(0.5)
    assert jinx_thresh["avg_combined_gd15"] == pytest.approx(500.0)


def test_visualize_and_cli_smoke(tmp_path: Path) -> None:
    rows = []
    for i in range(6):
        rows += _make_game_rows(
            f"S{i}",
            "Jinx",
            "Thresh",
            "Kai'Sa",
            "Nautilus",
            blue_win=1 if i < 5 else 0,
            gd15_blue=(400.0, 250.0),
            gd15_red=(100.0, 50.0),  # All-positive GD@15 edge case for TwoSlopeNorm
            include_team_rows=True,
        )
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    outdir = tmp_path / "out"
    args = SimpleNamespace(
        input=str(csv_path),
        pair="bot_sup",
        min_champ_games=4,
        min_duo_games=4,
        shrinkage_k=10.0,
        leagues="all",
        complete_only=False,
        outdir=str(outdir),
    )
    artifacts = run_pipeline(args)

    assert artifacts["audit"].exists()
    assert artifacts["bot_sup_csv"].exists()
    for key in ("bot_sup_lift_scatter", "bot_sup_wr_scatter", "bot_sup_heatmap"):
        assert artifacts[key].exists()
        assert artifacts[key].stat().st_size > 0

    audit_data = json.loads(artifacts["audit"].read_text(encoding="utf-8"))
    assert audit_data["unique_games"] == 6

    # Also verify all-NaN GD@15 plotting never crashes.
    nan_df = pd.read_csv(artifacts["bot_sup_csv"])
    nan_df["avg_combined_gd15"] = float("nan")
    nan_png = tmp_path / "nan_lift.png"
    assert plot_lift_scatter(nan_df, "Bot + Support", nan_png)
    assert plot_wr_scatter(nan_df, "Bot + Support", tmp_path / "nan_wr.png")
    assert plot_synergy_heatmap(nan_df, "Bot + Support", tmp_path / "nan_heat.png")
    assert nan_png.stat().st_size > 0
