"""Write two isolated, one-row-per-game files with the same analysis columns."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast.games import SLOTS

DRAFT = [f"M{i}" for i in range(7)]
LINEUP = [f"M{i}" for i in range(7, 12)]
MODELS = DRAFT + LINEUP
CONTEXT = [
    "experience",
    "comfort",
    "specialist",
    "team_form",
    "lineup_form",
    "gold_form",
    "shared_games",
    "roster_games",
    "min_career",
    "min_comfort",
    "new_to_pick",
    "min_teammate_games",
    "blue_roster_games",
    "red_roster_games",
    "changed_teams",
]
COLUMNS = [
    "gameid",
    "date",
    "league",
    "patch",
    "game_number",
    "blue_team",
    "red_team",
    "winner",
    "blue_win",
    *DRAFT,
    "M6_low",
    "M6_high",
    "team",
    "team_picks",
    *LINEUP,
    "no_picks",
    "known_roster_picks",
    "adjusted_draft",
    "M5_residual",
    *SLOTS,
    *[m + "_winner" for m in MODELS],
    "source",
    "sample",
    "platformId",
    "region",
    "rank_verified",
    "queue_verified",
    "gameDuration",
    "gameVersion",
    "series",
    "cutoff",
    "last_training_day",
    "training_games",
    "unseen_picks",
    "min_pair_history",
    "players_complete",
    *CONTEXT,
    "elo_gap",
    "pick_logit",
    "M6_rhat",
    "M6_bulk_ess",
    "M6_mcse",
]


def read(path):
    frame = pd.read_csv(path, keep_default_na=False, dtype=str)
    if frame.empty or not frame.gameid.is_unique or not frame.blue_win.isin(["0", "1"]).all():
        raise ValueError(f"Not a game-level forecast file: {path}")
    if not frame.winner.eq(np.where(frame.blue_win.eq("1"), "Blue", "Red")).all():
        raise ValueError("Inconsistent winner labels")
    return frame


def organized(drafts, lineups):
    a, b = read(drafts), read(lineups)
    if set(a.gameid) != set(b.gameid):
        raise ValueError("Mismatched organized game identifiers")
    b = b.set_index("gameid").reindex(a.gameid).reset_index()
    for key in ["cutoff", "blue_win", "blue_team", "red_team", "patch", *SLOTS]:
        if not a[key].equals(b[key]):
            raise ValueError(f"Organized replay mismatch in {key}")
    if not np.allclose(a.M2.astype(float), b.M2.astype(float), atol=1e-12, rtol=0):
        raise ValueError("M2 probabilities disagree")
    if not b["sample"].eq("organized").all():
        raise ValueError("Expected only organized-play records")
    out = a.join(b[b.columns.difference(a.columns)])
    out["source"] = "Oracle's Elixir"
    out["sample"] = "replay"
    out.loc[out.players_complete.eq("False"), CONTEXT] = ""
    return out.reindex(columns=COLUMNS, fill_value="")


def ranked(path):
    out = read(path)
    if not out.source.eq("gptilt/lol-basic-matches-challenger-10k").all():
        raise ValueError("Unexpected ranked sample")
    if set(out.columns) & set(LINEUP):
        raise ValueError("Unexpected lineup models in ranked input")
    return out.reindex(columns=COLUMNS, fill_value="")


def export(drafts, lineups, challenger, output):
    output.mkdir(parents=True, exist_ok=False)
    organized(drafts, lineups).to_csv(output / "LoL_Organized_2025-2026.csv", index=False)
    ranked(challenger).to_csv(output / "LoL_Challenger_Seeded_2025.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("drafts", "lineups", "challenger", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    export(**vars(parser.parse_args()))
