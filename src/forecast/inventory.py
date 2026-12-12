"""Measure coverage on eligible games and align historical fields to the replay."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .games import SLOTS

PLAYERS = [f"player_{col}" for col in SLOTS]
PICKS = [f"pick{i}" for i in range(1, 6)]
BANS = [f"ban{i}" for i in range(1, 6)]
FLAGS = [
    "players_complete",
    "team_ids",
    "first_pick",
    "ordered_picks",
    "picks_agree",
    "five_bans",
    "gold_10",
    "gold_15",
    "gold_20",
    "gold_25",
    "vision",
    "damage",
    "wards",
    "dragons",
    "barons",
    "declared_complete",
]


def field_group(name):
    if name in (
        "gameid",
        "url",
        "league",
        "year",
        "split",
        "playoffs",
        "date",
        "game",
        "patch",
        "datacompleteness",
    ):
        return "event metadata"
    if name in (
        "side",
        "teamname",
        "teamid",
        "playername",
        "playerid",
        "participantid",
        "position",
    ):
        return "lineup and role"
    if name in ("champion", "firstPick", *BANS, *PICKS):
        return "draft"
    if name in ("result", "gamelength"):
        return "outcome and duration"
    if name.endswith(("at10", "at15", "at20", "at25")):
        return "timed game state"
    if any(x in name for x in ("ward", "vision", "wpm", "vspm", "wcp")):
        return "vision"
    if any(
        x in name
        for x in (
            "dragon",
            "drake",
            "tower",
            "herald",
            "baron",
            "inhib",
            "grub",
            "atakhan",
            "elder",
            "turret",
        )
    ):
        return "objectives"
    return "combat and economy"


def complete(frame, columns, ids, size):
    """A complete game requires every specified field in every applicable row."""
    good = frame[columns].ne("").all(axis=1)
    return good.groupby(frame.gameid).sum().reindex(ids, fill_value=0).eq(size)


def align(raw, games):
    ids = pd.Index(games.gameid, name="gameid")
    raw = raw.loc[raw.gameid.isin(ids)]
    team = raw[raw.position == "team"]
    p = raw[raw.position != "team"].copy()
    p["slot"] = p.side + "_" + p.position
    p = p[p.slot.isin(SLOTS)]

    def wide(field):
        return p.pivot(index="gameid", columns="slot", values=field).reindex(
            index=ids, columns=SLOTS
        )

    if not np.array_equal(wide("champion").to_numpy(), games[SLOTS].to_numpy()):
        raise ValueError("Player picks do not match eligible game slots")
    # Never coalesce unknown players or count a duplicated ID as two starters.
    bad = p.playerid.eq("") | p.duplicated(["gameid", "playerid"], keep=False)
    p.loc[bad, "playerid"] = ""
    meta = wide("playerid").set_axis(PLAYERS, axis=1)
    meta["players_complete"] = meta.ne("").all(axis=1)
    meta["team_ids"] = complete(team, ["teamid"], ids, 2)
    meta["ordered_picks"] = complete(team, PICKS, ids, 2)
    meta["five_bans"] = complete(team, BANS, ids, 2)
    meta["picks_agree"] = meta.ordered_picks
    for side, slots in [("Blue", SLOTS[:5]), ("Red", SLOTS[5:])]:
        given = team[team.side == side].set_index("gameid").reindex(ids)
        matches = np.sort(given[PICKS].fillna("").to_numpy(), axis=1) == np.sort(
            games[slots].to_numpy(), axis=1
        )
        meta["picks_agree"] &= matches.all(axis=1)
    first = team[team.firstPick.isin(["0", "1"])].assign(flag=lambda d: d.firstPick.astype(int))
    first = first.groupby("gameid").flag.agg(["size", "sum"]).reindex(ids)
    meta["first_pick"] = first["size"].eq(2) & first["sum"].eq(1)
    for m in (10, 15, 20, 25):
        meta[f"gold_{m}"] = complete(p, [f"golddiffat{m}"], ids, 10)
    for field, label in [
        ("visionscore", "vision"),
        ("damagetochampions", "damage"),
        ("wardsplaced", "wards"),
    ]:
        meta[label] = complete(p, [field], ids, 10)
    for field in ("dragons", "barons"):
        meta[field] = complete(team, [field], ids, 2)
    meta["declared_complete"] = (
        p.datacompleteness.eq("complete").groupby(p.gameid).sum().reindex(ids).eq(10)
    )
    # The only in-game statistic available to training. Never access it for prediction.
    gold = wide("golddiffat15").apply(pd.to_numeric, errors="coerce")
    meta["past_gold"] = (
        gold.iloc[:, :5]
        .sum(axis=1, min_count=5)
        .where(gold.notna().all(axis=1) & gold.sum(axis=1).abs().le(5))
    )
    return meta


def audit(paths, games, output):
    parts, fields = [], []
    for path in paths:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
        for col in ("gameid", "position", "side", "champion", "playerid"):
            raw[col] = raw[col].str.strip()
        raw["position"] = raw.position.str.lower()
        subset = games[games.gameid.isin(raw.gameid)]
        if subset.empty:
            continue
        parts.append(align(raw, subset))
        eligible = raw.loc[raw.gameid.isin(subset.gameid)]
        for is_team, group in eligible.groupby(eligible.position.eq("team")):
            counts = group.ne("").sum()
            fields.extend(
                {
                    "file": path.name,
                    "row_type": "team" if is_team else "player",
                    "field": key,
                    "group": field_group(key),
                    "present": int(value),
                    "rows": len(group),
                }
                for key, value in counts.items()
            )
    detail = pd.DataFrame(fields)
    detail.to_csv(output / "fields_by_source.csv", index=False)
    keys = ["group", "field", "row_type"]
    summary = detail.groupby(keys, as_index=False)[["present", "rows"]].sum()
    summary["coverage"] = summary.present / summary.rows
    summary.to_csv(output / "fields.csv", index=False)
    g = games.join(pd.concat(parts), on="gameid", validate="one_to_one")
    if g[PLAYERS].isna().any().any():
        raise ValueError("Missing a source game")
    return g


def summarize(g):
    return {
        "games": len(g),
        "series": g.series.nunique(),
        "leagues": g.league.nunique(),
        "patches": g.patch.nunique(),
        "team_names": len(pd.unique(g[["blue_team", "red_team"]].to_numpy().ravel())),
        "champions": len(pd.unique(g[SLOTS].to_numpy().ravel())),
        "players": len(set(g[PLAYERS].to_numpy().ravel()) - {""}),
        "player_slots_missing": int((g[PLAYERS].to_numpy() == "").sum()),
        **{k: int(g[k].sum()) for k in FLAGS},
        "usable_gold_15": int(g.past_gold.notna().sum()),
    }


def coverage(games, output):
    year = games.date.dt.year
    for name, keys in [
        ("season", year),
        ("league", games.league),
        ("league_season", [games.league, year]),
    ]:
        rows = []
        for key, frame in games.groupby(keys):
            labels = {"league": key[0], "season": key[1]} if isinstance(key, tuple) else {name: key}
            rows.append({**labels, **summarize(frame)})
        pd.DataFrame(rows).to_csv(output / f"by_{name}.csv", index=False)
    pd.DataFrame(
        [
            {"period": key, **summarize(frame)}
            for key, frame in [
                ("all", games),
                ("replay", games[games.start >= pd.Timestamp("2025-01-01", tz="UTC")]),
            ]
        ]
    ).to_csv(output / "scope.csv", index=False)
