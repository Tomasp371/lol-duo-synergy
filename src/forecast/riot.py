"""Minimal Riot client and Match-V5 checks for the isolated ranked sample."""

from __future__ import annotations

import http.client
import json
import re
import sys
import time
from urllib.parse import quote, urlencode

ROUTES = {
    **dict.fromkeys(("NA1", "BR1", "LA1", "LA2"), "americas"),
    **dict.fromkeys(("EUW1", "EUN1", "TR1", "RU", "ME1"), "europe"),
    **dict.fromkeys(("KR", "JP1"), "asia"),
    **dict.fromkeys(("OC1", "SG2", "TW2", "VN2"), "sea"),
}
TIERS = ("CHALLENGER", "GRANDMASTER", "MASTER")
QUEUE = 420
PAGE_SIZE = 100
MATCH_ID = re.compile(r"[A-Z][A-Z0-9]*_[0-9]+")


class RiotError(RuntimeError):
    """An interrupted collection can resume with the same arguments and state."""


def request(host, path, key):
    # Explicit allowlist and no redirects. Never place the key in a URL.
    if host not in set(ROUTES.values()) | {p.lower() for p in ROUTES}:
        raise ValueError("Unknown Riot host")
    connection = http.client.HTTPSConnection(host + ".api.riotgames.com", timeout=30)
    try:
        connection.request("GET", path, headers={"X-Riot-Token": key, "Accept": "application/json"})
        response = connection.getresponse()
        return response.status, response.getheader("Retry-After"), response.read()
    finally:
        connection.close()


class Riot:
    def __init__(self, key, transport=request):
        if not key or not re.fullmatch(r"[!-~]+", key.strip()):
            raise RiotError("A Riot development or personal key is required")
        self._key = key.strip()
        self._transport = transport
        self._next = 0.0
        self.calls = 0

    def get(self, host, path, *, missing_ok=False):
        for attempt in range(5):
            time.sleep(max(0, self._next - time.monotonic()))
            self.calls += 1
            if self.calls % 50 == 0:
                print(f"Sending Riot request {self.calls} ...", file=sys.stderr, flush=True)
            self._next = time.monotonic() + 1.25
            try:
                status, retry, body = self._transport(host, path, self._key)
            except (OSError, http.client.HTTPException):
                status, retry = 503, None
            if status == 200:
                try:
                    return json.loads(body)
                except (UnicodeError, ValueError):
                    raise RiotError("Riot returned invalid JSON. Retry the same command.") from None
            if missing_ok and status == 404:
                return None
            if status in (401, 403):
                raise RiotError(
                    f"Riot denied access ({status}). Check your key and permissions, then resume."
                )
            if status != 429 and not 500 <= status < 600:
                raise RiotError(f"Unexpected Riot response ({status}). Progress saved.")
            delay = (
                int(retry) if retry and retry.isdigit() else (120 if status == 429 else 2**attempt)
            )
            self._next = max(self._next, time.monotonic() + delay)
            if attempt == 4:
                raise RiotError(f"Riot unavailable ({status}). Wait at least {delay}s and resume.")

    def ladder(self, platform, tier):
        path = f"/lol/league/v4/{tier.lower()}leagues/by-queue/RANKED_SOLO_5x5"
        data = self.get(platform.lower(), path)
        if (
            not isinstance(data, dict)
            or data.get("tier") != tier
            or data.get("queue") != "RANKED_SOLO_5x5"
        ):
            raise RiotError("Unexpected ladder tier or queue")
        entries = data.get("entries", [])
        if (
            not isinstance(entries, list)
            or not entries
            or not all(
                isinstance(row, dict) and isinstance(row.get("puuid"), str) and row["puuid"]
                for row in entries
            )
        ):
            raise RiotError("No usable account identifiers in the ranked ladder")
        return {row["puuid"] for row in entries}

    def history(self, platform, player, start, end, offset):
        params = urlencode(
            {
                "queue": QUEUE,
                "startTime": start,
                "endTime": end,
                "start": offset,
                "count": PAGE_SIZE,
            }
        )
        path = f"/lol/match/v5/matches/by-puuid/{quote(player, safe='')}/ids?{params}"
        matches = self.get(ROUTES[platform], path)
        if (
            not isinstance(matches, list)
            or len(matches) > PAGE_SIZE
            or not all(isinstance(m, str) and MATCH_ID.fullmatch(m) for m in matches)
        ):
            raise RiotError("Unexpected match history response")
        return matches

    def match(self, platform, match):
        return self.get(
            ROUTES[platform], f"/lol/match/v5/matches/{quote(match, safe='')}", missing_ok=True
        )
