"""Stand-alone GPTilt replay. No organized competition game or rating enters this run."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from run_forecast import save
from src.forecast.bayes import replay_bayes
from src.forecast.diagnostics import summarize_draws
from src.forecast.extended import predict, replay
from src.forecast.games import SLOTS
from src.forecast.metrics import calibration, scores

SOURCE = "gptilt/lol-basic-matches-challenger-10k"
ROLES = {"TOP": "top", "JUNGLE": "jng", "MIDDLE": "mid", "BOTTOM": "bot", "UTILITY": "sup"}
NAMES = {
    "FiddleSticks": "Fiddlesticks",
    "MonkeyKing": "Wukong",
    "Nunu": "Nunu & Willump",
    "Renata": "Renata Glasc",
}
REGIONS = ("americas", "asia", "europe")
PARAMS = {"m1_c": 0.01, "m2_c": 0.01, "half_life": 8}
SETTINGS = {m: {"rank": 4, "shrink": s} for m, s in (("M3", 0.25), ("M4", 0.05), ("M5", 0.125))}
MODELS = [f"M{i}" for i in range(7)]


def load_sample(folder):
    tables = {}
    files = {}
    for table, cols in [
        (
            "matches",
            [
                "matchId",
                "gameStartTimestamp",
                "gameEndTimestamp",
                "gameDuration",
                "gameVersion",
                "region",
                "platformId",
                "winner_team_id",
                "endOfGameResult",
            ],
        ),
        (
            "participants",
            [
                "matchId",
                "teamId",
                "championName",
                "teamPosition",
                "win",
                "gameEndedInEarlySurrender",
            ],
        ),
    ]:
        chunks = []
        for region in REGIONS:
            # Use only the publisher's configured splits, never the train_region copies.
            file = folder / table / f"region_{region}-00000.parquet"
            files[str(file.relative_to(folder))] = hashlib.sha256(file.read_bytes()).hexdigest()
            chunks.append(pd.read_parquet(file, columns=cols))
        tables[table] = pd.concat(chunks, ignore_index=True)
    games, rejected = prepare(tables["matches"], tables["participants"])
    return games, rejected, files


def canonical(name):
    if name in NAMES:
        return NAMES[name]
    # Keep public champion spellings in the draft vocabulary.
    return DISPLAY.get(re.sub("[^a-z0-9]", "", name.lower()), name)


DISPLAY = {
    re.sub("[^a-z0-9]", "", name.lower()): name
    for name in [
        "Aurelion Sol",
        "Bel'Veth",
        "Cho'Gath",
        "Dr. Mundo",
        "Jarvan IV",
        "K'Sante",
        "Kai'Sa",
        "Kha'Zix",
        "Kog'Maw",
        "Lee Sin",
        "Master Yi",
        "Miss Fortune",
        "Nunu & Willump",
        "Rek'Sai",
        "Renata Glasc",
        "Tahm Kench",
        "Twisted Fate",
        "Vel'Koz",
        "Xin Zhao",
        "LeBlanc",
        "Wukong",
    ]
}


def prepare(matches, players, *, source=SOURCE, league="Challenger-seeded", queue_verified=False):
    m = matches.set_index("matchId", verify_integrity=True).copy()
    if m.index.hasnans or set(m.index) != set(players.matchId):
        raise ValueError("Match identifiers differ between tables")
    p = players.copy()
    p["slot"] = p.teamId.map({100: "Blue", 200: "Red"}) + "_" + p.teamPosition.map(ROLES)
    g = p.groupby("matchId", sort=False)
    reason = pd.Series("", index=m.index, name="reason")

    def require(ok, why):
        reason.loc[reason.eq("") & ~ok.reindex(m.index, fill_value=False)] = why

    require(~g.gameEndedInEarlySurrender.any(), "early_end")
    require(m.gameDuration.ge(300), "under_five_minutes")
    require(
        m.endOfGameResult.eq("GameComplete") & m.gameEndTimestamp.gt(m.gameStartTimestamp),
        "invalid_completion",
    )
    require(g.size().eq(10) & g.slot.nunique().eq(10), "incomplete_roles")
    require(
        g.championName.nunique().eq(10) & p.championName.ne("").groupby(p.matchId).all(),
        "invalid_picks",
    )
    same = p.teamId.eq(p.matchId.map(m.winner_team_id)).eq(p.win)
    require(m.winner_team_id.isin([100, 200]) & same.groupby(p.matchId).all(), "winner_conflict")
    m = m[reason.eq("")].copy()
    p = p[p.matchId.isin(m.index)].copy()
    p["champion"] = p.championName.map(canonical)
    wide = p.pivot(index="matchId", columns="slot", values="champion").reindex(columns=SLOTS)
    if not wide.nunique(axis=1).eq(10).all():
        raise ValueError("Champion normalization collision")
    m = m.join(wide)
    m["gameid"] = m.index
    m["date"] = pd.to_datetime(m.gameStartTimestamp, unit="ms", utc=True)
    m["end"] = pd.to_datetime(m.gameEndTimestamp, unit="ms", utc=True).dt.floor("D")
    m["start"] = m.date.dt.floor("D")
    m["blue_win"] = m.winner_team_id.eq(100).astype(int)
    m["series"] = m.gameid

    def patch_label(version):
        major, minor = map(int, version.split(".")[:2])
        return f"{major}.{minor:02d}"

    m["patch"] = m.gameVersion.map(patch_label)
    m["league"] = league
    m["rank_verified"] = False
    m["queue_verified"] = queue_verified
    m["source"] = source
    for field in ("blue_team", "red_team", "game_number"):
        m[field] = ""
    drop = ["gameStartTimestamp", "gameEndTimestamp", "winner_team_id", "endOfGameResult"]
    return m.drop(columns=drop).sort_values(["date", "gameid"]).reset_index(drop=True), reason[
        reason.ne("")
    ]


def run(folder, output, jobs):
    games, rejected, files = load_sample(folder)
    output.mkdir(parents=True, exist_ok=False)
    rejected.to_csv(output / "exclusions.csv")
    start = pd.Timestamp("2025-03-24", tz="UTC")
    stop = games.start.max() + pd.Timedelta(days=1)
    point = predict(replay(games, start, stop, PARAMS, jobs), SETTINGS)
    replay_bayes(games, start, PARAMS, output / "draws", jobs)
    pred, diagnostics = summarize_draws(point, output / "draws")
    diagnostics.to_csv(output / "diagnostics.csv", index=False)
    scores(pred, MODELS).to_csv(output / "metrics.csv", index=False)
    calibration(pred, MODELS).to_csv(output / "calibration.csv", index=False)
    out = games.merge(
        pred[["gameid", *pred.columns.difference(games.columns)]],
        on="gameid",
        how="left",
        validate="one_to_one",
    )
    out["winner"] = np.where(out.blue_win, "Blue", "Red")
    out["sample"] = np.where(out.cutoff.isna(), "initial_history", "replay")
    for name in MODELS:
        out[name + "_winner"] = np.where(
            out[name].isna(), "", np.where(out[name] >= 0.5, "Blue", "Red")
        )
    first = [
        "gameid",
        "date",
        "league",
        "patch",
        "game_number",
        "blue_team",
        "red_team",
        "winner",
        "blue_win",
        *MODELS,
        "M6_low",
        "M6_high",
        *SLOTS,
        *[m + "_winner" for m in MODELS],
        "sample",
        "platformId",
        "region",
        "queue_verified",
        "rank_verified",
        "gameDuration",
        "source",
    ]
    out[first + [k for k in out if k not in first]].to_csv(output / "predictions.csv", index=False)
    save(
        output / "run.json",
        {
            "source": SOURCE,
            "files": files,
            "history": len(out) - len(pred),
            "scored": len(pred),
            "weeks": int(pred.cutoff.nunique()),
            "exclusions": rejected.value_counts().to_dict(),
            "platforms": out.platformId.value_counts().to_dict(),
            "start": str(out.date.min()),
            "end": str(out.date.max()),
        },
    )
    print(scores(pred, MODELS).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    run(args.folder, args.output, args.jobs)
