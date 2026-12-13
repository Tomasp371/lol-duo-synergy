# How much ranked data does each tier add?

The first pilot measures the number of distinct ranked solo/duo games found by sampling 100 accounts per tier over the same seven complete days in North America. A game found through five players gets one chance of selection. The collector counts games before requesting match details, so a large ladder can be evaluated cheaply.

## Run locally

Use Python 3.11 or 3.12 on the forecasting branch. Sign in to the [Riot Developer Portal](https://developer.riotgames.com/) with your Riot account. Enter the development key at the hidden terminal prompt when the command asks. Keep it out of chat, commands and source files. For an unattended local run, the script can read the environment variable `RIOT_API_KEY` instead.

From the repository root, run the following commands.

```bash
python -m pip install -r requirements-forecast.txt
python collect_ranked.py
```

The defaults select platform `NA1`, up to 100 accounts each from Challenger, Grandmaster and Master, seven days ending at midnight today in Coordinated Universal Time (UTC), and up to 100 new match detail requests. With one history page per account and no retries, 403 requests take about 8½ minutes at the configured pace. Additional pages and rate limits extend that time. Use `--details 0` for discovery alone.

The program prints the exclusive end date at startup. To fill in more of the same sample, reuse that date, platform, number of days, account count and output directory. For example, the following command covers December 5 through December 11 inclusive and requests up to 500 additional details per invocation.

```bash
python collect_ranked.py --platform NA1 --end 2026-12-12 --days 7 --per-tier 100 --details 500
```

Use one process per output directory. History pages and individual match decisions are saved as they arrive. After an interruption, repeat the command. [Development keys expire after 24 hours](https://developer.riotgames.com/docs/portal). For ongoing personal research, see the personal key option on the same page. The client spaces requests by at least 1.25 seconds and respects Riot's retry delay when rate limited.

## Read the outputs

- `runs/riot/ranked_matches.csv` is a cumulative comma-separated values (CSV) file using the [same 86 analysis columns](../../export_analysis.py) as the earlier exports. It includes picks, assigned roles, patch, platform, timestamps, duration and outcome. Team names and forecasts stay blank. Only this new file receives Riot games. The existing organized and Challenger-sourced files are untouched.
- The dated report in `runs/riot/` describes one window at the time it was run. Each tier shows the ladder size, sampled accounts, distinct matches, and the incremental count after earlier tiers. The order is Challenger, Grandmaster, then Master. For example, a match shared by a Challenger and a Master counts toward both distinct counts and only the Challenger increment. `accepted_incremental` counts validated games so far. Check `status.pending` before interpreting those counts as final. `total_exported` covers every window in this directory.
- `runs/riot/collection.sqlite3` is the local database. It links each sampled account number to its tier and match references. Riot account identifiers are cleared from the seed table as each history finishes. Keep the database private and together with the export. Reusing it prevents repeated detail requests across windows. A fresh directory starts an independent collection.

## Interpretation and checks

[League-V4 and Match-V5](https://developer.riotgames.com/apis) supply a current ladder snapshot and historical games. A stable hash orders accounts within each tier and full match identifiers within the detail queue. The collector filters histories to the requested platform, verifies [queue 420](https://static.developer.riotgames.com/docs/lol/queues.json) in the details and checks the start time against the window. It excludes early endings, games under five minutes, incomplete or duplicate roles, duplicate champions and inconsistent winners. Missing match responses are marked unavailable. The export uses the server-prefixed identifier as the unique key.

`rank_verified=False` means the historical ranks of all ten players are unknown. `queue_verified=True` means Riot identified the queue in that game's details. Backfilling from the current ladder can favor players who climbed during the window. Use this pilot to measure coverage. For a forecast evaluation, freeze the account sample before the evaluation period and score future games in time order. Keep any ladder identifiers, postgame role assignments and results out of draft features. Evaluate transfer to organized play separately on held-out organized games.

## Offline duplication check

The [archived participant data](../lineups/README.md) contain 10,002 full match identifiers and 10,001 distinct numeric suffixes. For instance, `TR1_1612372210` and `LA1_1612372210` have opposite winners. Among the 300 accounts with the most appearances, 19,654 player-game references point to 7,764 unique games. Repeating every insert added zero rows. This deliberately high-overlap sample tests the storage logic. The live overlap rate remains unknown.

To reproduce the check, install PyArrow and place the three configured participant files under `data/gptilt/participants/` as described in the [archive instructions](../lineups/README.md). Run this Python block from the repository root.

```python
import sqlite3
from pathlib import Path
import pandas as pd
from collect_ranked import initialize, record_ids
from ranked_sample import REGIONS

base = Path("data/gptilt/participants")
refs = pd.concat(
    pd.read_parquet(base / f"region_{r}-00000.parquet", columns=["matchId", "puuid"])
    for r in REGIONS
).dropna().drop_duplicates()
print(refs.matchId.nunique(), refs.matchId.str.split("_").str[-1].nunique())
groups = refs.groupby("puuid").matchId
top = groups.size().sort_values(ascending=False, kind="stable").head(300)
db = sqlite3.connect(":memory:")
initialize(db)
db.execute("INSERT INTO batches(batch) VALUES ('archive')")
for seed, player in enumerate(top.index):
    db.execute("INSERT INTO seeds(id,batch) VALUES (?,'archive')", (seed,))
    ids = groups.get_group(player).tolist()
    record_ids(db, seed, ids)
    assert record_ids(db, seed, ids) == 0
print(db.execute("SELECT count(*), count(DISTINCT gid) FROM sightings").fetchone())
db.close()
```
