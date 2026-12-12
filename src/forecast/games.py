"""Turn Oracle's Elixir player files into one validated row per game."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

from src.clean import PLAYER_POSITIONS, REQUIRED_COLUMNS, clean_match_data

FIELDS = [*REQUIRED_COLUMNS, "date", "teamname"]
SIDES = ("Blue", "Red")
SLOTS = [f"{side}_{role}" for side in SIDES for role in PLAYER_POSITIONS]


def patch_key(value: str) -> tuple[int, int]:
    """Parse patch text numerically, keeping 16.1 and 16.10 distinct."""
    if not re.fullmatch(r"\d+\.\d+", value):
        raise ValueError(f"Invalid patch {value!r}")
    major, minor = value.split(".")
    return int(major), int(minor)


def game_rows(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return valid games and the first rejection reason per excluded game."""
    if raw.gameid.isna().any() or raw.gameid.str.strip().eq("").any():
        raise ValueError("Missing game identifier")
    ids = pd.Index(raw.gameid.str.strip().unique(), name="gameid")
    rows, _ = clean_match_data(raw)
    rows["date"] = pd.to_datetime(rows.date, errors="coerce", utc=True)
    rows["teamname"] = rows.teamname.str.strip().replace("", pd.NA)
    groups = rows.groupby("gameid", sort=False)
    rejected = pd.Series("", index=ids, name="reason")

    def require(ok: pd.Series, reason: str) -> None:
        failed = ~ok.reindex(ids).astype("boolean").fillna(False)
        rejected.loc[failed & rejected.eq("")] = reason

    require(groups.size().eq(10), "incomplete_or_invalid_rows")
    require(rows.side.isin(SIDES).groupby(rows.gameid).all(), "invalid_side")
    require(groups.champion.nunique().eq(10), "nonunique_picks")
    for col in ("date", "league", "patch", "gamelength"):
        require(groups[col].count().eq(10) & groups[col].nunique().eq(1), "invalid_" + col)
    require(groups.patch.first().str.fullmatch(r"\d+\.\d+", na=False), "invalid_patch")
    by_side = rows.groupby(["gameid", "side"], sort=False)
    require(by_side.size().eq(5).groupby(level=0).sum().eq(2), "invalid_slots")
    require(
        groups.teamname.count().eq(10)
        & groups.teamname.nunique().eq(2)
        & by_side.teamname.nunique().eq(1).groupby(level=0).all(),
        "invalid_teams",
    )
    require(
        groups.result.sum().eq(5) & by_side.result.nunique().eq(1).groupby(level=0).all(),
        "invalid_outcome",
    )
    # clean_match_data already rejects repeated (game, side, role) rows.
    rows = rows.loc[rows.gameid.isin(rejected.index[rejected.eq("")])]
    games = rows.groupby("gameid")[["date", "league", "patch"]].first()
    games["blue_win"] = rows[rows.side == "Blue"].groupby("gameid").result.first()
    teams = rows.groupby(["gameid", "side"]).teamname.first().unstack().reindex(columns=SIDES)
    teams.columns = ["blue_team", "red_team"]
    picks = rows.assign(slot=rows.side + "_" + rows.position).pivot(
        index="gameid", columns="slot", values="champion"
    )
    return games.join(teams).join(picks.reindex(columns=SLOTS)).reset_index(), rejected[
        rejected.ne("")
    ]


def group_series(games: pd.DataFrame) -> pd.DataFrame:
    """Conservatively group nearby meetings of the same teams, including side swaps."""
    g = games.sort_values(["date", "gameid"]).reset_index(drop=True).copy()
    if g.empty:
        raise ValueError("No eligible games")
    blue, red = g.blue_team.str.casefold(), g.red_team.str.casefold()
    pair = [g.league, blue.where(blue < red, red), red.where(blue < red, blue)]
    gap = g.date.groupby(pair, sort=False).diff()
    # This can merge back-to-back rematches. It keeps them in one evaluation block.
    g["series"] = g.gameid.where(gap.isna() | (gap > pd.Timedelta(hours=36))).groupby(pair).ffill()
    dates = g.groupby("series").date
    g["start"] = dates.transform("min").dt.floor("D")
    g["end"] = dates.transform("max").dt.floor("D")
    return g


def load_games(paths: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    frames, rejections, sources = [], [], []
    for path in paths:
        raw = pd.read_csv(path, dtype=str, usecols=FIELDS, keep_default_na=False)
        frame, reject = game_rows(raw)
        frames.append(frame)
        rejections.append(reject)
        with path.open("rb") as stream:
            fingerprint = hashlib.sha256(stream.read()).hexdigest()
        sources.append(
            {
                "file": path.name,
                "sha256": fingerprint,
                "games": len(frame),
                "excluded": len(reject),
                "rows": len(raw),
            }
        )
    games = pd.concat(frames, ignore_index=True)
    dropped = pd.concat(rejections).reset_index()
    if len(set(games.gameid).union(dropped.gameid)) != len(games) + len(dropped):
        raise ValueError("Duplicate game identifiers across files. Use one snapshot per season.")
    return group_series(games), dropped, sources
