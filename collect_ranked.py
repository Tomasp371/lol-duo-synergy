"""Collect an isolated, resumable Riot ranked solo/duo sample."""

from __future__ import annotations

import argparse
import csv
import getpass
import hashlib
import json
import os
import sqlite3
import sys
import warnings
from collections import Counter
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from export_analysis import COLUMNS
from ranked_sample import prepare
from src.forecast.riot import PAGE_SIZE, QUEUE, ROUTES, TIERS, Riot, RiotError

SOURCE = "Riot Match-V5"


def initialize(db):
    db.executescript("""
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS batches (
            batch TEXT PRIMARY KEY, observed TEXT, ladder_sizes TEXT, first INTEGER, stop INTEGER
        );
        CREATE TABLE IF NOT EXISTS seeds (
            id INTEGER PRIMARY KEY, batch TEXT REFERENCES batches, tier TEXT, account TEXT,
            cursor INTEGER DEFAULT 0, foreign_ids INTEGER DEFAULT 0, UNIQUE(batch,account)
        );
        CREATE TABLE IF NOT EXISTS games (
            gid TEXT PRIMARY KEY, status TEXT DEFAULT 'pending', draft TEXT, started INTEGER
        );
        CREATE TABLE IF NOT EXISTS sightings (
            seed INTEGER REFERENCES seeds, gid TEXT REFERENCES games, PRIMARY KEY(seed,gid)
        );
        CREATE INDEX IF NOT EXISTS by_match ON sightings(gid);
        CREATE VIEW IF NOT EXISTS observed_games AS
            SELECT s.batch, s.tier, g.gid, CASE WHEN g.status='accepted' AND
                (g.started < b.first OR g.started >= b.stop)
                THEN 'outside_window' ELSE g.status END AS status
            FROM sightings r JOIN games g USING(gid) JOIN seeds s ON s.id=r.seed
                 JOIN batches b USING(batch);
    """)


def digest(value):
    return hashlib.sha256(value.encode()).digest()


def snapshot(db, client, platform, batch, first, stop, per_tier):
    if db.execute("SELECT 1 FROM batches WHERE batch=?", (batch,)).fetchone():
        return
    observed = datetime.now(UTC).isoformat(timespec="seconds")
    sizes, selected, seen = {}, [], set()
    for tier in TIERS:
        players = client.ladder(platform, tier)
        sizes[tier] = len(players)
        # If the ladder moves between requests, give the higher tier precedence.
        chosen = sorted(players - seen, key=lambda p: digest(platform + "|" + p))[:per_tier]
        selected.extend((batch, tier, p) for p in chosen)
        seen.update(players)
    with db:
        db.execute(
            "INSERT INTO batches VALUES(?,?,?,?,?)",
            (batch, observed, json.dumps(sizes), first, stop),
        )
        db.executemany("INSERT INTO seeds(batch,tier,account) VALUES(?,?,?)", selected)


def record_ids(db, seed, ids):
    db.executemany("INSERT OR IGNORE INTO games(gid) VALUES(?)", ((gid,) for gid in ids))
    before = db.total_changes
    db.executemany("INSERT OR IGNORE INTO sightings VALUES(?,?)", ((seed, gid) for gid in ids))
    return db.total_changes - before


def discover(db, client, platform, batch, first, stop):
    seeds = db.execute(
        "SELECT id,account,cursor FROM seeds WHERE batch=? AND account IS NOT NULL", (batch,)
    ).fetchall()
    for seed, player, offset in seeds:
        pages = set()
        while True:
            page = client.history(platform, player, first, stop - 1, offset)
            if len(page) == PAGE_SIZE:
                fingerprint = digest("|".join(page))
                if fingerprint in pages:
                    raise RiotError("Repeated history page. Progress saved.")
                pages.add(fingerprint)
            local = [gid for gid in page if gid.startswith(platform + "_")]
            done = len(page) < PAGE_SIZE
            offset += len(page)
            with db:
                added = record_ids(db, seed, local)
                if not done and len(local) == len(page) and not added:
                    raise RiotError("Repeated history page. Progress saved.")
                db.execute(
                    """UPDATE seeds SET account=?,cursor=?,foreign_ids=foreign_ids+?
                              WHERE id=?""",
                    (None if done else player, offset, len(page) - len(local), seed),
                )
            if done:
                break


def normalize(platform, gid, payload):
    """Check the actual queue and winner, then use the same draft checks as the archive."""
    if payload is None:
        return "unavailable", None, None
    info = payload["info"]
    if payload["metadata"]["matchId"] != gid or info["platformId"] != platform:
        raise RiotError("Riot returned mismatched game identifiers. Progress saved.")
    if info["queueId"] != QUEUE:
        return "wrong_queue", None, None
    if info["endOfGameResult"] != "GameComplete":
        return "invalid_completion", None, None
    teams = info["teams"]
    if (
        len(teams) != 2
        or {t["teamId"] for t in teams} != {100, 200}
        or not all(isinstance(t["win"], bool) for t in teams)
        or sum(t["win"] for t in teams) != 1
    ):
        return "winner_conflict", None, None
    fields = (
        "gameStartTimestamp",
        "gameEndTimestamp",
        "gameDuration",
        "gameVersion",
        "endOfGameResult",
        "platformId",
    )
    match = {key: info[key] for key in fields}
    match.update(
        matchId=gid,
        region=ROUTES[platform],
        winner_team_id=next(t["teamId"] for t in teams if t["win"]),
    )
    people = info["participants"]
    if len(people) != 10:
        return "incomplete_roles", None, None
    players = [
        {
            "matchId": gid,
            "teamId": p["teamId"],
            "championName": p["championName"],
            "teamPosition": p.get("teamPosition"),
            "win": p["win"],
            "gameEndedInEarlySurrender": p.get("gameEndedInEarlySurrender", False),
        }
        for p in people
    ]
    games, rejected = prepare(
        pd.DataFrame([match]),
        pd.DataFrame(players),
        source=SOURCE,
        league="Master+ seeded",
        queue_verified=True,
    )
    if len(rejected):
        return rejected.iloc[0], None, None
    row = games.iloc[0].to_dict()
    row.update(
        date=row["date"].isoformat(), winner="Blue" if row["blue_win"] else "Red", sample="unscored"
    )
    return (
        "accepted",
        {key: row[key] for key in COLUMNS if key in row},
        info["gameStartTimestamp"] // 1000,
    )


def fetch_details(db, client, platform, batch, budget):
    # Sample unique matches, so a game with ten sampled players gets one chance.
    results = db.execute(
        "SELECT DISTINCT gid FROM observed_games WHERE batch=? AND status='pending'", (batch,)
    )
    pending = sorted((r[0] for r in results), key=digest)
    for gid in pending[:budget]:
        payload = client.match(platform, gid)
        try:
            status, row, started = normalize(platform, gid, payload)
        except (KeyError, TypeError, ValueError, IndexError, AttributeError):
            raise RiotError(
                "Unexpected match fields. Check the Riot schema before resuming."
            ) from None
        with db:
            db.execute(
                "UPDATE games SET status=?,draft=?,started=? WHERE gid=?",
                (status, json.dumps(row) if row else None, started, gid),
            )
    return min(len(pending), budget)


def summarize(db, batch):
    observed, sizes, first, stop = db.execute(
        "SELECT observed,ladder_sizes,first,stop FROM batches WHERE batch=?", (batch,)
    ).fetchone()
    seeds = Counter()
    foreign = 0
    for tier, skipped in db.execute("SELECT tier,foreign_ids FROM seeds WHERE batch=?", (batch,)):
        seeds[tier] += 1
        foreign += skipped
    by_tier = {tier: set() for tier in TIERS}
    status = {}
    references = 0
    for tier, gid, state in db.execute(
        "SELECT tier,gid,status FROM observed_games WHERE batch=?", (batch,)
    ):
        by_tier[tier].add(gid)
        status[gid] = state
        references += 1
    tiers = {}
    sizes = json.loads(sizes)
    seen = set()
    for tier, ids in by_tier.items():
        added = ids - seen
        tiers[tier] = {
            "ladder": sizes[tier],
            "sampled": seeds[tier],
            "distinct": len(ids),
            "incremental": len(added),
            "accepted_incremental": sum(status[i] == "accepted" for i in added),
        }
        seen.update(ids)
    return {
        "batch": batch,
        "ladder_observed_at": observed,
        "start": datetime.fromtimestamp(first, UTC).isoformat(),
        "end_exclusive": datetime.fromtimestamp(stop, UTC).isoformat(),
        "tiers": tiers,
        "foreign_references_skipped": foreign,
        "player_match_references": references,
        "distinct_matches": len(status),
        "repeat_references": references - len(status),
        "status": Counter(status.values()),
    }


def export(db, output, report):
    """Rebuild the cumulative file atomically, including a match once across all batches."""
    target = output / "ranked_matches.csv"
    tmp = target.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        rows = db.execute("""SELECT draft FROM games WHERE gid IN
              (SELECT gid FROM observed_games WHERE status='accepted') ORDER BY started,gid""")
        count = 0
        for count, (draft,) in enumerate(rows, 1):
            writer.writerow(json.loads(draft))
    tmp.replace(target)
    report["total_exported"] = count
    (output / (report["batch"] + ".json")).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


def collect(client, output, platform, end, days, per_tier, details):
    batch = f"{platform}_{end.isoformat()}_{days}d_{per_tier}each"
    stop = int(datetime(end.year, end.month, end.day, tzinfo=UTC).timestamp())
    first = stop - days * 86400
    output.mkdir(parents=True, exist_ok=True)
    state = output / "collection.sqlite3"
    if (output / "ranked_matches.csv").exists() and not state.exists():
        raise RiotError(
            "Found a ranked export without its collection state. Choose a new --output."
        )
    with closing(sqlite3.connect(state)) as db:
        initialize(db)
        snapshot(db, client, platform, batch, first, stop, per_tier)
        discover(db, client, platform, batch, first, stop)
        count = fetch_details(db, client, platform, batch, details)
        report = summarize(db, batch)
        report["details_this_run"] = count
        report["requests_this_run"] = client.calls
        export(db, output, report)
        return report


def private_key():
    key = os.getenv("RIOT_API_KEY")
    if key:
        return key
    if sys.stdin.isatty():
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                return getpass.getpass("Riot developer key (hidden): ")
            except (getpass.GetPassWarning, EOFError):
                pass
    raise RiotError("Use a private terminal or set RIOT_API_KEY locally.")


def main():
    today = datetime.now(UTC).date()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", type=str.upper, choices=sorted(ROUTES), default="NA1")
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=today,
        help="Exclusive end date at midnight UTC (default today)",
    )
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--per-tier", type=int, default=100)
    parser.add_argument(
        "--details",
        type=int,
        default=100,
        help="Maximum new detail lookups. Use 0 for discovery only.",
    )
    parser.add_argument("--output", type=Path, default=Path("runs/riot"))
    args = parser.parse_args()
    if (
        not 1 <= args.days <= (args.end - date(1970, 1, 1)).days
        or args.per_tier < 1
        or args.details < 0
        or args.end > today
    ):
        parser.error(
            "Use positive days and accounts, a nonnegative budget and an end date through today."
        )
    try:
        client = Riot(private_key())
        print(
            f"Sampling {args.platform} through --end {args.end} (exclusive). Resume with this date.",
            flush=True,
        )
        report = collect(client, **vars(args))
    except (RiotError, KeyboardInterrupt) as exc:
        parser.exit(1, f"{exc or 'Stopped. Resume with the same window.'}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
