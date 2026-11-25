"""Data loading, schema validation, and cleaning for Oracle's Elixir CSVs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "gameid",
    "league",
    "patch",
    "side",
    "position",
    "champion",
    "result",
    "gamelength",
    "datacompleteness",
    "golddiffat15",
)

PLAYER_POSITIONS: tuple[str, ...] = ("top", "jng", "mid", "bot", "sup")

TIER1_LEAGUES: tuple[str, ...] = (
    "LCK",
    "LPL",
    "LEC",
    "LCS",
    "LTA",
    "LTAN",
    "LTAS",
    "MSI",
    "WLD",
    "WLDS",
)

CORE_NON_NULL_COLUMNS: tuple[str, ...] = (
    "gameid",
    "side",
    "position",
    "champion",
    "result",
    "gamelength",
)


def _normalize_text_column(series: pd.Series, lowercase: bool = False) -> pd.Series:
    """Strip whitespace from string values while preserving missing values."""
    cleaned = series.astype("string").str.strip()
    if lowercase:
        cleaned = cleaned.str.lower()
    return cleaned.replace("", pd.NA)


def clean_match_data(
    df: pd.DataFrame,
    complete_only: bool = False,
    leagues: str = "all",
    min_gamelength: int = 300,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and clean raw Oracle's Elixir match rows, returning (df, audit)."""
    if leagues not in {"all", "tier1"}:
        raise ValueError(f"Unsupported leagues filter '{leagues}'. Expected 'all' or 'tier1'.")

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required Oracle's Elixir columns: {', '.join(missing)}")

    work = df.copy()
    raw_rows = int(len(work))

    for col in ("gameid", "league", "patch", "side", "champion"):
        work[col] = _normalize_text_column(work[col], lowercase=False)
    for col in ("position", "datacompleteness"):
        work[col] = _normalize_text_column(work[col], lowercase=True)

    # Drop team summary rows (and any other non-player positions), keeping null positions for null audit.
    non_player_mask = work["position"].notna() & ~work["position"].isin(PLAYER_POSITIONS)
    dropped_team_rows = int(non_player_mask.sum())
    work = work.loc[~non_player_mask].copy()

    # Drop rows missing core identifiers or outcome/duration fields.
    null_core_mask = work[list(CORE_NON_NULL_COLUMNS)].isna().any(axis=1)
    dropped_null_core_rows = int(null_core_mask.sum())
    work = work.loc[~null_core_mask].copy()

    # Coerce numeric columns and filter remakes or malformed results/durations.
    work["result"] = pd.to_numeric(work["result"], errors="coerce")
    work["gamelength"] = pd.to_numeric(work["gamelength"], errors="coerce")
    work["golddiffat15"] = pd.to_numeric(work["golddiffat15"], errors="coerce")

    valid_outcome_mask = work["result"].isin([0, 1]) & work["gamelength"].notna() & (work["gamelength"] >= min_gamelength)
    dropped_remake_rows = int((~valid_outcome_mask).sum())
    work = work.loc[valid_outcome_mask].copy()
    work["result"] = work["result"].astype(int)

    # Optionally restrict to rows flagged as "complete" by Oracle's Elixir.
    dropped_incomplete_rows = 0
    if complete_only:
        complete_mask = work["datacompleteness"] == "complete"
        dropped_incomplete_rows = int((~complete_mask).sum())
        work = work.loc[complete_mask].copy()

    # Drop entire matches containing duplicate (gameid, side, position) entries.
    dup_mask = work.duplicated(subset=["gameid", "side", "position"], keep=False)
    corrupt_gameids = work.loc[dup_mask, "gameid"].dropna().unique()
    dropped_corrupt_gameids = int(len(corrupt_gameids))
    if dropped_corrupt_gameids > 0:
        before_corrupt = len(work)
        work = work.loc[~work["gameid"].isin(corrupt_gameids)].copy()
        dropped_corrupt_rows = int(before_corrupt - len(work))
    else:
        dropped_corrupt_rows = 0

    # Optionally restrict to Tier-1 leagues.
    filtered_non_tier1_rows = 0
    if leagues == "tier1":
        tier1_mask = work["league"].fillna("").str.upper().isin(TIER1_LEAGUES)
        filtered_non_tier1_rows = int((~tier1_mask).sum())
        work = work.loc[tier1_mask].copy()

    matched_leagues = sorted(work["league"].dropna().astype(str).unique().tolist())
    unique_games = int(work["gameid"].nunique())
    clean_rows = int(len(work))

    audit: dict[str, Any] = {
        "raw_rows": raw_rows,
        "dropped_team_rows": dropped_team_rows,
        "dropped_null_core_rows": dropped_null_core_rows,
        "dropped_remake_rows": dropped_remake_rows,
        "dropped_incomplete_rows": dropped_incomplete_rows,
        "dropped_corrupt_gameids": dropped_corrupt_gameids,
        "dropped_corrupt_rows": dropped_corrupt_rows,
        "filtered_non_tier1_rows": filtered_non_tier1_rows,
        "clean_rows": clean_rows,
        "unique_games": unique_games,
        "leagues_filter": leagues,
        "complete_only": complete_only,
        "matched_leagues": matched_leagues,
    }

    return work.reset_index(drop=True), audit


def load_and_clean(
    csv_path: str | Path,
    complete_only: bool = False,
    leagues: str = "all",
    min_gamelength: int = 300,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read an Oracle's Elixir CSV from disk and run validation/cleaning."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Input CSV not found: {path}")

    raw_df = pd.read_csv(path, low_memory=False)
    return clean_match_data(
        raw_df,
        complete_only=complete_only,
        leagues=leagues,
        min_gamelength=min_gamelength,
    )
