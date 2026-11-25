"""Duo pairing, baseline winrate calculation, synergy lift, and formatting."""

from __future__ import annotations

import math

import pandas as pd

PAIR_MODES: dict[str, tuple[str, str]] = {
    "bot_sup": ("bot", "sup"),
    "mid_jng": ("mid", "jng"),
}

BASELINE_MODES: tuple[str, ...] = ("leave_pair_out", "inclusive")

SYNERGY_COLUMNS: list[str] = [
    "duo",
    "champion_a",
    "champion_b",
    "games",
    "wins",
    "pick_rate",
    "actual_wr",
    "baseline_wr_a",
    "baseline_wr_b",
    "expected_wr",
    "raw_lift",
    "smoothed_lift",
    "wilson_low",
    "wilson_high",
    "avg_combined_gd15",
    "gd15_coverage",
    "champ_a_games",
    "champ_b_games",
    "other_games_a",
    "other_games_b",
    "co_pick_share_a",
    "co_pick_share_b",
]


def wilson_ci(wins: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute a 95% Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)

    p = float(wins) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def pair_duos(df: pd.DataFrame, pair_mode: str) -> pd.DataFrame:
    """Pair same-team role partners (e.g., bot+sup or mid+jng) with 1:1 integrity checks."""
    if pair_mode not in PAIR_MODES:
        raise ValueError(f"Unsupported pair_mode '{pair_mode}'. Choose from: {', '.join(PAIR_MODES)}")

    pos_a, pos_b = PAIR_MODES[pair_mode]
    cols = ["gameid", "side", "champion", "result", "golddiffat15"]

    df_a = df.loc[df["position"] == pos_a, cols].copy()
    df_b = df.loc[df["position"] == pos_b, cols].copy()

    paired = pd.merge(
        df_a,
        df_b,
        on=["gameid", "side"],
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )

    if not paired.empty and not (paired["result_a"] == paired["result_b"]).all():
        raise ValueError("Mismatched match result values between paired teammates on the same side.")

    paired["result"] = paired["result_a"].astype(int)
    paired["combined_gd15"] = paired["golddiffat15_a"] + paired["golddiffat15_b"]
    return paired


def _compute_role_baselines(df: pd.DataFrame, position: str, suffix: str) -> pd.DataFrame:
    """Compute individual champion games, wins, and winrate in a specific role."""
    role_df = df.loc[df["position"] == position]
    if role_df.empty:
        return pd.DataFrame(
            columns=[
                f"champion_{suffix}",
                f"champ_{suffix}_games",
                f"champ_{suffix}_wins",
                f"baseline_wr_{suffix}",
            ]
        )

    grouped = (
        role_df.groupby("champion", as_index=False)
        .agg(
            games=("result", "count"),
            wins=("result", "sum"),
            wr=("result", "mean"),
        )
        .rename(
            columns={
                "champion": f"champion_{suffix}",
                "games": f"champ_{suffix}_games",
                "wins": f"champ_{suffix}_wins",
                "wr": f"baseline_wr_{suffix}",
            }
        )
    )
    return grouped


def compute_synergy(
    df: pd.DataFrame,
    pair_mode: str = "bot_sup",
    min_champ_games: int = 30,
    min_duo_games: int = 15,
    shrinkage_k: float = 20.0,
    baseline_mode: str = "leave_pair_out",
    min_other_games: int = 10,
) -> pd.DataFrame:
    """Compute duo pick rate, expected winrate, raw/smoothed synergy lift, and GD@15 stats."""
    if pair_mode not in PAIR_MODES:
        raise ValueError(f"Unsupported pair_mode '{pair_mode}'. Choose from: {', '.join(PAIR_MODES)}")
    if baseline_mode not in BASELINE_MODES:
        raise ValueError(f"Unsupported baseline_mode '{baseline_mode}'. Choose from: {', '.join(BASELINE_MODES)}")
    if min_champ_games < 1:
        raise ValueError(f"min_champ_games must be >= 1, got {min_champ_games}.")
    if min_duo_games < 1:
        raise ValueError(f"min_duo_games must be >= 1, got {min_duo_games}.")
    if not math.isfinite(shrinkage_k) or shrinkage_k < 0.0:
        raise ValueError(f"shrinkage_k must be a finite number >= 0, got {shrinkage_k}.")
    if baseline_mode == "leave_pair_out" and min_other_games < 1:
        raise ValueError(f"min_other_games must be >= 1 when baseline_mode='leave_pair_out', got {min_other_games}.")
    if baseline_mode == "inclusive" and min_other_games < 0:
        raise ValueError(f"min_other_games must be >= 0 when baseline_mode='inclusive', got {min_other_games}.")

    pos_a, pos_b = PAIR_MODES[pair_mode]
    base_a = _compute_role_baselines(df, pos_a, "a")
    base_b = _compute_role_baselines(df, pos_b, "b")

    paired = pair_duos(df, pair_mode)
    if paired.empty:
        return pd.DataFrame(columns=SYNERGY_COLUMNS)

    total_team_games = int(len(paired))

    agg = (
        paired.groupby(["champion_a", "champion_b"], as_index=False)
        .agg(
            games=("result", "count"),
            wins=("result", "sum"),
            gd15_valid_games=("combined_gd15", "count"),
            avg_combined_gd15=("combined_gd15", "mean"),
        )
    )

    agg = agg.merge(base_a, on="champion_a", how="left").merge(base_b, on="champion_b", how="left")
    agg["other_games_a"] = agg["champ_a_games"] - agg["games"]
    agg["other_games_b"] = agg["champ_b_games"] - agg["games"]
    agg["other_wins_a"] = agg["champ_a_wins"] - agg["wins"]
    agg["other_wins_b"] = agg["champ_b_wins"] - agg["wins"]
    agg["co_pick_share_a"] = agg["games"] / agg["champ_a_games"]
    agg["co_pick_share_b"] = agg["games"] / agg["champ_b_games"]

    eligible = agg.loc[
        (agg["champ_a_games"] >= min_champ_games)
        & (agg["champ_b_games"] >= min_champ_games)
        & (agg["games"] >= min_duo_games)
        & (agg["other_games_a"] >= min_other_games)
        & (agg["other_games_b"] >= min_other_games)
    ].copy()

    if eligible.empty:
        return pd.DataFrame(columns=SYNERGY_COLUMNS)

    if baseline_mode == "leave_pair_out":
        eligible["baseline_wr_a"] = eligible["other_wins_a"] / eligible["other_games_a"]
        eligible["baseline_wr_b"] = eligible["other_wins_b"] / eligible["other_games_b"]

    eligible["duo"] = eligible["champion_a"].astype(str) + " + " + eligible["champion_b"].astype(str)
    eligible["pick_rate"] = (eligible["games"] / float(total_team_games)) * 100.0
    eligible["actual_wr"] = eligible["wins"] / eligible["games"]
    eligible["expected_wr"] = (eligible["baseline_wr_a"] + eligible["baseline_wr_b"] - 0.5).clip(0.0, 1.0)
    eligible["raw_lift"] = eligible["actual_wr"] - eligible["expected_wr"]
    eligible["smoothed_lift"] = (eligible["games"] / (eligible["games"] + float(shrinkage_k))) * eligible["raw_lift"]

    ci_bounds = [wilson_ci(w, int(n)) for w, n in zip(eligible["wins"], eligible["games"])]
    eligible["wilson_low"] = [low for low, _ in ci_bounds]
    eligible["wilson_high"] = [high for _, high in ci_bounds]
    eligible["gd15_coverage"] = eligible["gd15_valid_games"] / eligible["games"]

    eligible = eligible.sort_values(
        by=["smoothed_lift", "games", "duo"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    return eligible[SYNERGY_COLUMNS]


def format_markdown_table(
    synergy_df: pd.DataFrame,
    top_n: int = 10,
    ascending: bool = False,
) -> str:
    """Format top or bottom N duos as a clean GitHub Markdown table."""
    if synergy_df.empty:
        return "_No duos met the minimum sample-size thresholds._"

    subset = (
        synergy_df.sort_values(
            by=["smoothed_lift", "games", "duo"],
            ascending=[ascending, False, True],
        )
        .head(top_n)
        .copy()
    )

    lines = [
        "| Duo | Games | Pick Rate | Actual WR | Expected WR | Raw Lift | Smoothed Lift | Avg GD@15 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in subset.itertuples(index=False):
        gd15_str = "N/A" if pd.isna(row.avg_combined_gd15) else f"{row.avg_combined_gd15:+.0f}"
        lines.append(
            f"| {row.duo} | {int(row.games)} | {row.pick_rate:.2f}% | "
            f"{row.actual_wr * 100:.1f}% | {row.expected_wr * 100:.1f}% | "
            f"{row.raw_lift * 100:+.1f}% | {row.smoothed_lift * 100:+.1f}% | {gd15_str} |"
        )
    return "\n".join(lines)
