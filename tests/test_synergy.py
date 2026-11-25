"""Unit, regression, and smoke tests for cleaning, synergy math, visualization, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from run_analysis import run_pipeline
from src.clean import clean_match_data
from src.synergy import compute_synergy
from src.visualize import _configure_games_log_xaxis, plot_lift_scatter, plot_synergy_heatmap, plot_wr_scatter

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_game_rows(
    gameid: str,
    blue_bot: str,
    blue_sup: str,
    red_bot: str,
    red_sup: str,
    blue_win: int = 1,
    league: str = "LCK",
    gamelength: int = 1800,
    datacompleteness: str | None = "complete",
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
    corrupt.append(dict(corrupt[0], champion="Caitlyn"))
    df = pd.DataFrame(rows + corrupt)

    cleaned, audit = clean_match_data(df)

    assert audit["dropped_corrupt_gameids"] == 1
    assert audit["dropped_corrupt_rows"] == 5
    assert set(cleaned["gameid"]) == {"GOOD_1"}


def test_tier1_includes_lta_north_and_south() -> None:
    rows = []
    rows += _make_game_rows("G_LTA_N", "Jinx", "Thresh", "Kai'Sa", "Nautilus", league="LTA N")
    rows += _make_game_rows("G_LTA_S", "Ashe", "Lulu", "Ezreal", "Karma", league="LTA S")
    rows += _make_game_rows("G_LCK", "Caitlyn", "Lux", "Varus", "Braum", league="LCK")
    rows += _make_game_rows("G_MINOR", "Sivir", "Yuumi", "Draven", "Leona", league="NACL")

    cleaned, audit = clean_match_data(pd.DataFrame(rows), leagues="tier1")

    assert audit["unique_games"] == 3
    assert audit["filtered_non_tier1_rows"] == 4
    assert audit["matched_leagues"] == ["LCK", "LTA N", "LTA S"]
    assert set(cleaned["gameid"]) == {"G_LTA_N", "G_LTA_S", "G_LCK"}


def test_complete_only_counts_blank_and_partial_rows() -> None:
    rows = []
    for i in range(18):
        rows += _make_game_rows(f"COMP_{i}", "Jinx", "Thresh", "Kai'Sa", "Nautilus", datacompleteness="complete")
    # Add 2 matches (8 rows) mixing blank, None, and partial completeness values.
    bad_a = _make_game_rows("BAD_A", "Jinx", "Thresh", "Kai'Sa", "Nautilus", datacompleteness="partial")
    bad_b = _make_game_rows("BAD_B", "Jinx", "Thresh", "Kai'Sa", "Nautilus", datacompleteness="")
    bad_b[0]["datacompleteness"] = None
    bad_b[1]["datacompleteness"] = "   "
    rows += bad_a + bad_b

    cleaned, audit = clean_match_data(pd.DataFrame(rows), complete_only=True)

    assert audit["raw_rows"] == 80
    assert audit["dropped_incomplete_rows"] == 8
    assert audit["clean_rows"] == 72
    total_dropped = (
        audit["dropped_team_rows"]
        + audit["dropped_null_core_rows"]
        + audit["dropped_remake_rows"]
        + audit["dropped_incomplete_rows"]
        + audit["dropped_corrupt_rows"]
        + audit["filtered_non_tier1_rows"]
    )
    assert audit["raw_rows"] - total_dropped == audit["clean_rows"]
    assert len(cleaned) == 72


def test_exact_synergy_lift_math() -> None:
    # 6 matches = 12 team-games:
    # - Jinx + Thresh: 2W / 2G (100% actual WR)
    # - Jinx overall: 2W / 4G (0.50); outside Jinx+Thresh: 0W / 2G (0.00)
    # - Thresh overall: 2W / 4G (0.50); outside Jinx+Thresh: 0W / 2G (0.00)
    rows = []
    rows += _make_game_rows("G1", "Jinx", "Thresh", "Kai'Sa", "Nautilus", blue_win=1)
    rows += _make_game_rows("G2", "Jinx", "Thresh", "Kai'Sa", "Nautilus", blue_win=1)
    rows += _make_game_rows("G3", "Jinx", "Lulu", "Ezreal", "Karma", blue_win=0)
    rows += _make_game_rows("G4", "Jinx", "Lulu", "Caitlyn", "Karma", blue_win=0)
    rows += _make_game_rows("G5", "Ashe", "Karma", "Ezreal", "Thresh", blue_win=1)
    rows += _make_game_rows("G6", "Ashe", "Karma", "Caitlyn", "Thresh", blue_win=1)

    cleaned, _ = clean_match_data(pd.DataFrame(rows))

    # Leave-pair-out baseline
    lpo = compute_synergy(
        cleaned,
        pair_mode="bot_sup",
        min_champ_games=4,
        min_duo_games=2,
        shrinkage_k=2.0,
        baseline_mode="leave_pair_out",
        min_other_games=2,
    )
    jt_lpo = lpo.loc[lpo["duo"] == "Jinx + Thresh"].iloc[0]
    assert jt_lpo["baseline_wr_a"] == pytest.approx(0.00)
    assert jt_lpo["baseline_wr_b"] == pytest.approx(0.00)
    assert jt_lpo["expected_wr"] == pytest.approx(0.00)
    assert jt_lpo["actual_wr"] == pytest.approx(1.00)
    assert jt_lpo["raw_lift"] == pytest.approx(1.00)
    assert jt_lpo["smoothed_lift"] == pytest.approx(0.50)
    assert jt_lpo["pick_rate"] == pytest.approx((2.0 / 12.0) * 100.0)
    assert jt_lpo["co_pick_share_a"] == pytest.approx(0.50)
    assert jt_lpo["co_pick_share_b"] == pytest.approx(0.50)

    # Inclusive baseline
    inc = compute_synergy(
        cleaned,
        pair_mode="bot_sup",
        min_champ_games=4,
        min_duo_games=2,
        shrinkage_k=2.0,
        baseline_mode="inclusive",
        min_other_games=0,
    )
    jt_inc = inc.loc[inc["duo"] == "Jinx + Thresh"].iloc[0]
    assert jt_inc["baseline_wr_a"] == pytest.approx(0.50)
    assert jt_inc["baseline_wr_b"] == pytest.approx(0.50)
    assert jt_inc["expected_wr"] == pytest.approx(0.50)
    assert jt_inc["actual_wr"] == pytest.approx(1.00)
    assert jt_inc["raw_lift"] == pytest.approx(0.50)
    assert jt_inc["smoothed_lift"] == pytest.approx(0.25)


def test_locked_in_duo_excluded_under_leave_pair_out_and_flagged_under_inclusive() -> None:
    rows = []
    for i in range(100):
        rows += _make_game_rows(
            f"LOCK_{i}",
            "HeroA",
            "HeroB",
            f"OppBot_{i % 5}",
            f"OppSup_{i % 5}",
            blue_win=1 if i < 60 else 0,
        )

    cleaned, _ = clean_match_data(pd.DataFrame(rows))

    # Default leave-pair-out excludes locked-in duos with zero alternative-partner games.
    lpo = compute_synergy(
        cleaned,
        pair_mode="bot_sup",
        min_champ_games=30,
        min_duo_games=15,
        shrinkage_k=20.0,
        baseline_mode="leave_pair_out",
        min_other_games=1,
    )
    assert "HeroA + HeroB" not in set(lpo["duo"])

    # Inclusive mode retains it with exact negative self-inclusion lift and exposes co_pick_share == 1.0.
    inc = compute_synergy(
        cleaned,
        pair_mode="bot_sup",
        min_champ_games=30,
        min_duo_games=15,
        shrinkage_k=20.0,
        baseline_mode="inclusive",
        min_other_games=0,
    )
    row = inc.loc[inc["duo"] == "HeroA + HeroB"].iloc[0]
    assert row["actual_wr"] == pytest.approx(0.60)
    assert row["expected_wr"] == pytest.approx(0.70)
    assert row["raw_lift"] == pytest.approx(-0.10)
    assert row["smoothed_lift"] == pytest.approx(-(100.0 / 120.0) * 0.10)
    assert row["other_games_a"] == 0
    assert row["other_games_b"] == 0
    assert row["co_pick_share_a"] == pytest.approx(1.0)
    assert row["co_pick_share_b"] == pytest.approx(1.0)


def test_thresholds_filter_small_samples() -> None:
    rows = []
    for i in range(4):
        rows += _make_game_rows(f"A{i}", "Jinx", "Thresh", "Kai'Sa", "Nautilus", blue_win=1)
    rows += _make_game_rows("B1", "Ashe", "Lulu", "Ezreal", "Karma", blue_win=1)

    cleaned, _ = clean_match_data(pd.DataFrame(rows))
    res = compute_synergy(
        cleaned,
        pair_mode="bot_sup",
        min_champ_games=4,
        min_duo_games=4,
        shrinkage_k=20.0,
        baseline_mode="inclusive",
        min_other_games=0,
    )

    assert set(res["duo"]) == {"Jinx + Thresh", "Kai'Sa + Nautilus"}


def test_bayesian_shrinkage_penalizes_small_n() -> None:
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
    res = compute_synergy(
        cleaned,
        pair_mode="bot_sup",
        min_champ_games=20,
        min_duo_games=15,
        shrinkage_k=20.0,
        min_other_games=10,
    )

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
    res = compute_synergy(
        cleaned,
        pair_mode="bot_sup",
        min_champ_games=2,
        min_duo_games=2,
        shrinkage_k=5.0,
        baseline_mode="inclusive",
        min_other_games=0,
    )

    jinx_thresh = res.loc[res["duo"] == "Jinx + Thresh"].iloc[0]
    assert jinx_thresh["gd15_coverage"] == pytest.approx(0.5)
    assert jinx_thresh["avg_combined_gd15"] == pytest.approx(500.0)


def test_rejects_negative_shrinkage_and_invalid_thresholds() -> None:
    rows = _make_game_rows("G1", "Jinx", "Thresh", "Kai'Sa", "Nautilus")
    cleaned, _ = clean_match_data(pd.DataFrame(rows))

    with pytest.raises(ValueError, match="shrinkage_k"):
        compute_synergy(cleaned, shrinkage_k=-100.0)
    with pytest.raises(ValueError, match="min_champ_games"):
        compute_synergy(cleaned, min_champ_games=0)
    with pytest.raises(ValueError, match="min_duo_games"):
        compute_synergy(cleaned, min_duo_games=0)
    with pytest.raises(ValueError, match="min_other_games"):
        compute_synergy(cleaned, baseline_mode="leave_pair_out", min_other_games=0)

    proc = subprocess.run(
        [sys.executable, "run_analysis.py", "--input", "dummy.csv", "--shrinkage-k", "-100"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "--shrinkage-k" in proc.stderr


def test_rerun_with_zero_qualifying_pairs_clears_stale_charts(tmp_path: Path) -> None:
    rows = []
    for i in range(5):
        rows += _make_game_rows(f"R{i}", "Jinx", "Thresh", "Kai'Sa", "Nautilus", blue_win=1)
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    outdir = tmp_path / "out"
    first_args = SimpleNamespace(
        input=str(csv_path),
        pair="bot_sup",
        min_champ_games=4,
        min_duo_games=4,
        shrinkage_k=10.0,
        baseline="inclusive",
        min_other_games=0,
        leagues="all",
        complete_only=False,
        outdir=str(outdir),
    )
    first_artifacts = run_pipeline(first_args)
    chart_paths = [
        first_artifacts["bot_sup_lift_scatter"],
        first_artifacts["bot_sup_wr_scatter"],
        first_artifacts["bot_sup_heatmap"],
    ]
    assert all(path.exists() for path in chart_paths)

    second_args = SimpleNamespace(**vars(first_args))
    second_args.min_duo_games = 999
    second_artifacts = run_pipeline(second_args)

    empty_df = pd.read_csv(second_artifacts["bot_sup_csv"])
    assert empty_df.empty
    for path in chart_paths:
        assert not path.exists()


def test_rerun_with_single_pair_clears_other_mode_outputs(tmp_path: Path) -> None:
    rows = []
    for i in range(5):
        rows += _make_game_rows(f"M{i}", "Jinx", "Thresh", "Kai'Sa", "Nautilus", blue_win=1)
        for side, win, mid, jng in (
            ("Blue", 1, "Azir", "Vi"),
            ("Red", 0, "Orianna", "Viego"),
        ):
            rows.append(
                {
                    "gameid": f"M{i}",
                    "league": "LCK",
                    "patch": "15.01",
                    "side": side,
                    "position": "mid",
                    "champion": mid,
                    "result": win,
                    "gamelength": 1800,
                    "datacompleteness": "complete",
                    "golddiffat15": 150.0 if side == "Blue" else -150.0,
                }
            )
            rows.append(
                {
                    "gameid": f"M{i}",
                    "league": "LCK",
                    "patch": "15.01",
                    "side": side,
                    "position": "jng",
                    "champion": jng,
                    "result": win,
                    "gamelength": 1800,
                    "datacompleteness": "complete",
                    "golddiffat15": 100.0 if side == "Blue" else -100.0,
                }
            )
    csv_path = tmp_path / "both_modes.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    outdir = tmp_path / "out"
    sub_keep = outdir / "tier1" / "keep.txt"
    sub_keep.parent.mkdir(parents=True, exist_ok=True)
    sub_keep.write_text("preserve me", encoding="utf-8")

    first_args = SimpleNamespace(
        input=str(csv_path),
        pair="all",
        min_champ_games=4,
        min_duo_games=4,
        shrinkage_k=10.0,
        baseline="inclusive",
        min_other_games=0,
        leagues="all",
        complete_only=False,
        outdir=str(outdir),
    )
    first_artifacts = run_pipeline(first_args)
    for key in (
        "bot_sup_csv",
        "bot_sup_lift_scatter",
        "bot_sup_wr_scatter",
        "bot_sup_heatmap",
        "mid_jng_csv",
        "mid_jng_lift_scatter",
        "mid_jng_wr_scatter",
        "mid_jng_heatmap",
    ):
        assert first_artifacts[key].exists()

    second_args = SimpleNamespace(**vars(first_args))
    second_args.pair = "bot_sup"
    second_artifacts = run_pipeline(second_args)

    assert second_artifacts["bot_sup_csv"].exists()
    for key in ("bot_sup_lift_scatter", "bot_sup_wr_scatter", "bot_sup_heatmap"):
        assert second_artifacts[key].exists()

    for stale_key in ("mid_jng_csv", "mid_jng_lift_scatter", "mid_jng_wr_scatter", "mid_jng_heatmap"):
        assert not first_artifacts[stale_key].exists()

    assert sub_keep.exists()
    assert sub_keep.read_text(encoding="utf-8") == "preserve me"
    audit_data = json.loads(second_artifacts["audit"].read_text(encoding="utf-8"))
    assert audit_data["run_config"]["pair"] == "bot_sup"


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
            gd15_red=(100.0, 50.0),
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
        baseline="inclusive",
        min_other_games=0,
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

    nan_df = pd.read_csv(artifacts["bot_sup_csv"])
    nan_df["avg_combined_gd15"] = float("nan")
    nan_png = tmp_path / "nan_lift.png"
    assert plot_lift_scatter(nan_df, "Bot + Support", nan_png)
    assert plot_wr_scatter(nan_df, "Bot + Support", tmp_path / "nan_wr.png")
    assert plot_synergy_heatmap(nan_df, "Bot + Support", tmp_path / "nan_heat.png")
    assert nan_png.stat().st_size > 0


def test_scatter_uses_log_games_axis_with_expected_ticks() -> None:
    import matplotlib.pyplot as plt

    # Tight fit: [15..180] does not stretch out to unused 300 tick.
    fig, ax = plt.subplots()
    _configure_games_log_xaxis(ax, pd.Series([15, 42, 180]))
    assert ax.get_xscale() == "log"
    assert [int(t) for t in ax.get_xticks()] == [15, 30, 60, 120]
    low, high = ax.get_xlim()
    assert low < 15.0
    assert high < 220.0
    plt.close(fig)

    # Full range up to 310 includes 300 tick cleanly.
    fig_full, ax_full = plt.subplots()
    _configure_games_log_xaxis(ax_full, pd.Series([15, 80, 310]))
    assert [int(t) for t in ax_full.get_xticks()] == [15, 30, 60, 120, 300]
    assert [lbl.get_text() for lbl in ax_full.get_xticklabels()] == ["15", "30", "60", "120", "300"]
    plt.close(fig_full)

    # Tier-1 range [10..85] fits tightly around [10, 15, 30, 60].
    fig_t1, ax_t1 = plt.subplots()
    _configure_games_log_xaxis(ax_t1, pd.Series([10, 25, 85]))
    assert [int(t) for t in ax_t1.get_xticks()] == [10, 15, 30, 60]
    assert ax_t1.get_xlim()[1] < 105.0
    plt.close(fig_t1)
