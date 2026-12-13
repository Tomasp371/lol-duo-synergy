"""Network-free checks for the separate ranked collection."""

import csv
import json
import sqlite3
from contextlib import closing
from datetime import UTC, date, datetime
from urllib.parse import parse_qs, urlsplit

import pytest

from collect_ranked import collect, normalize, private_key
from export_analysis import COLUMNS
from ranked_sample import ROLES
from src.forecast.riot import PAGE_SIZE, TIERS, Riot, RiotError

END = date(2026, 4, 8)
START = int(datetime(2026, 4, 1, tzinfo=UTC).timestamp())
CHAMPS = ["Ornn", "Vi", "Ahri", "Lucian", "Nami", "MonkeyKing", "Amumu", "Azir", "Jinx", "Lulu"]


def fixture(gid):
    return {
        "metadata": {"matchId": gid},
        "info": {
            "gameStartTimestamp": START * 1000,
            "gameEndTimestamp": (START + 1700) * 1000,
            "gameVersion": "16.10.1",
            "gameDuration": 1700,
            "endOfGameResult": "GameComplete",
            "platformId": gid.split("_")[0],
            "queueId": 420,
            "teams": [{"teamId": 100, "win": True}, {"teamId": 200, "win": False}],
            "participants": [
                {
                    "teamId": 100 if i < 5 else 200,
                    "championName": name,
                    "teamPosition": list(ROLES)[i % 5],
                    "win": i < 5,
                    "puuid": "private-player",
                }
                for i, name in enumerate(CHAMPS)
            ],
        },
    }


class FakeRiot:
    def __init__(self):
        self.calls = 0
        self.pages = []
        self.details = []
        self.histories = {"CHALLENGER": [1, 2], "GRANDMASTER": [2, 3], "MASTER": [1, 3, 4]}
        self.interrupt = False

    def ladder(self, platform, tier):
        return {tier, "CHALLENGER"}

    def history(self, platform, player, start, end, offset):
        self.pages.append((player, offset))
        if offset and self.interrupt:
            raise RiotError("Interrupted")
        return [f"{platform}_{n}" for n in self.histories[player][offset : offset + PAGE_SIZE]]

    def match(self, platform, gid):
        self.details.append(gid)
        return fixture(gid)


def test_overlap_pilot_and_cached_export(tmp_path):
    api = FakeRiot()
    args = (api, tmp_path, "NA1", END, 7, 100)
    pilot = collect(*args, 0)
    assert pilot["player_match_references"] == 7
    assert pilot["distinct_matches"] == 4
    assert pilot["repeat_references"] == 3
    assert [pilot["tiers"][t]["incremental"] for t in TIERS] == [2, 1, 1]
    assert not api.details
    assert collect(*args, 2)["status"] == {"accepted": 2, "pending": 2}
    full = collect(*args, 100)
    assert full["total_exported"] == 4 and len(api.pages) == 3
    path = tmp_path / "ranked_matches.csv"
    original = path.read_bytes()
    assert collect(*args, 100)["details_this_run"] == 0
    assert collect(api, tmp_path, "NA1", END, 8, 1, 100)["details_this_run"] == 0
    assert len(api.details) == 4
    assert path.read_bytes() == original
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and list(rows[0]) == COLUMNS
    assert rows[0]["Red_top"] == "Wukong"
    assert rows[0]["queue_verified"] == "True" and rows[0]["rank_verified"] == "False"
    assert rows[0]["patch"] == "16.10" and rows[0]["winner"] == "Blue"
    assert rows[0]["M0"] == rows[0]["M10"] == ""
    assert b"private-player" not in original
    with closing(sqlite3.connect(tmp_path / "collection.sqlite3")) as db:
        assert db.execute("select count(account) from seeds").fetchone()[0] == 0
    assert collect(api, tmp_path, "KR", END, 7, 1, 100)["total_exported"] == 8


def test_history_page_resume_and_time_filter(tmp_path):
    api = FakeRiot()
    api.histories["CHALLENGER"] = list(range(1, 103))
    api.interrupt = True
    args = (api, tmp_path, "NA1", END, 7, 1)
    with pytest.raises(RiotError):
        collect(*args, 1)
    api.interrupt = False
    assert collect(*args, 1)["distinct_matches"] == 102
    assert api.pages[:3] == [("CHALLENGER", 0), ("CHALLENGER", 100), ("CHALLENGER", 100)]
    report = collect(api, tmp_path, "NA1", END, 6, 1, 1)
    assert report["status"]["outside_window"] == 2
    assert report["total_exported"] == 2  # Both qualify for the original seven-day window.


def test_invalid_games():
    def outcome(**info):
        game = fixture("NA1_1")
        game["info"].update(info)
        return normalize("NA1", "NA1_1", game)[0]

    assert outcome(queueId=440) == "wrong_queue"
    assert outcome(gameDuration=100) == "under_five_minutes"
    assert outcome(endOfGameResult="Abort") == "invalid_completion"
    assert normalize("NA1", "NA1_1", None)[0] == "unavailable"
    with pytest.raises(RiotError):
        normalize("NA1", "NA1_1", fixture("NA1_2"))
    for field, value, reason in [
        ("teamPosition", "JUNGLE", "incomplete_roles"),
        ("championName", "Vi", "invalid_picks"),
        ("win", False, "winner_conflict"),
        ("gameEndedInEarlySurrender", True, "early_end"),
    ]:
        people = fixture("NA1_1")["info"]["participants"]
        people[0][field] = value
        assert outcome(participants=people) == reason


def test_routes_rate_limit_and_secret(monkeypatch):
    calls, waits = [], []
    replies = iter(
        [
            (429, "15", b""),
            (
                200,
                None,
                json.dumps(
                    {"tier": "MASTER", "queue": "RANKED_SOLO_5x5", "entries": [{"puuid": "test/p"}]}
                ),
            ),
            (200, None, b'["NA1_2"]'),
            (403, None, b"sensitive"),
        ]
    )

    def transport(host, path, key):
        assert key == "sensitive"
        calls.append((host, path))
        return next(replies)

    monkeypatch.setattr("src.forecast.riot.time.sleep", waits.append)
    monkeypatch.setenv("RIOT_API_KEY", "sensitive")
    api = Riot(private_key(), transport)
    assert api.ladder("NA1", "MASTER") == {"test/p"}
    assert 14 < waits[1] <= 15
    assert calls[0] == ("na1", "/lol/league/v4/masterleagues/by-queue/RANKED_SOLO_5x5")
    assert api.history("NA1", "test/p", START, START + 3600, 100) == ["NA1_2"]
    host, path = calls[2]
    assert host == "americas" and "test%2Fp" in path
    params = parse_qs(urlsplit(path).query)
    assert params["queue"] == ["420"] and params["start"] == ["100"]
    with pytest.raises(RiotError, match="403") as err:
        api.match("KR", "KR_3")
    assert calls[-1][0] == "asia"
    assert "sensitive" not in str(err.value) + str(calls)


def test_recover_after_key_expiry_without_repeating_details(tmp_path, monkeypatch):
    requested = []

    def transport(host, path, key):
        if host == "na1":
            tier = next(t for t in TIERS if t.lower() + "leagues" in path)
            return (
                200,
                None,
                json.dumps(
                    {"tier": tier, "queue": "RANKED_SOLO_5x5", "entries": [{"puuid": tier}]}
                ),
            )
        if "by-puuid" in path:
            return 200, None, json.dumps(["NA1_5", "NA1_6", "LA1_5"])
        gid = path.split("/")[-1]
        requested.append(gid)
        if len(requested) == 2:
            return 403, None, b""
        return 200, None, json.dumps(fixture(gid))

    monkeypatch.setattr("src.forecast.riot.time.sleep", lambda t: None)
    args = (tmp_path, "NA1", END, 7, 1, 100)
    with pytest.raises(RiotError, match="403"):
        collect(Riot("expired", transport), *args)
    report = collect(Riot("replacement", transport), *args)
    assert report["requests_this_run"] == 1 and report["total_exported"] == 2
    assert report["foreign_references_skipped"] == 3
    assert requested[0] != requested[1] == requested[2]
    assert all(b"replacement" not in f.read_bytes() for f in tmp_path.iterdir())


def test_missing_database_preserves_previous_file(tmp_path):
    path = tmp_path / "ranked_matches.csv"
    path.write_text("original")
    with pytest.raises(RiotError, match="collection state"):
        collect(FakeRiot(), tmp_path, "KR", END, 7, 1, 1)
    assert path.read_text() == "original"
