"""People who visit the online version: who they are, and how long they have left today.

A visitor's browser keeps a secret token, which is their account. Time is
counted against the account, and also against the device and its network, so
clearing the browser or picking a new name doesn't buy more of it. No website
can recognise a device perfectly, so a limit for everyone together has the last
word on what a day can cost.
"""

import hashlib
import hmac
import ipaddress
import json
import re
import secrets
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

CONVERSATION_SECONDS = 5 * 60
NETWORK_MINUTES = 60  # for everyone behind one internet connection

TABLES = """
CREATE TABLE IF NOT EXISTS guests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,  -- never reused, since usage refers to it
    token TEXT UNIQUE NOT NULL,  -- hashed
    name TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS usage (
    who TEXT NOT NULL,
    day TEXT NOT NULL,
    seconds REAL NOT NULL,
    PRIMARY KEY (who, day)
);
CREATE TABLE IF NOT EXISTS secret (key TEXT NOT NULL);
"""


@dataclass(frozen=True)
class Guest:
    id: int
    name: str
    device: str
    network: str


class Guests:
    def __init__(
        self,
        path: Path | str,
        minutes_each: float = 8,
        minutes_total: float = 240,
        today: Callable[[], date] = date.today,
    ) -> None:
        self.seconds_each = minutes_each * 60
        self.seconds_total = minutes_total * 60
        self.today = today
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, autocommit=True, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.execute("PRAGMA synchronous = NORMAL")
        self.db.executescript(TABLES)
        if not self.db.execute("SELECT key FROM secret").fetchone():
            self.db.execute("INSERT INTO secret VALUES (?)", [secrets.token_hex(32)])
        self.key = bytes.fromhex(self.db.execute("SELECT key FROM secret").fetchone()[0])

    def sign_in(self, token: str, name: str, address: str, traits: object) -> tuple[Guest, str]:
        """Find this visitor's account, or open one. Returns it with its token."""
        network = self._hash("network", _network(address))
        device = self._hash("device", network, json.dumps(traits, sort_keys=True)[:1000])

        found = self.db.execute(
            "SELECT id, name FROM guests WHERE token = ?", [self._hash("token", token)]
        ).fetchone()
        if not found:
            # Always a fresh account, even if the name or the device looks familiar.
            # Two people can share both, and mustn't see each other's memories.
            token = secrets.token_urlsafe(32)
            found = self.db.execute(
                "INSERT INTO guests (token, name) VALUES (?, ?) RETURNING id, name",
                [self._hash("token", token), clean_name(name)],
            ).fetchone()
        return Guest(*found, device, network), token

    def forget(self, token: str) -> None:
        """Delete an account and its memories. Time already used stays used."""
        self.db.execute("DELETE FROM guests WHERE token = ?", [self._hash("token", token)])

    def spend(self, guest: Guest, seconds: float) -> None:
        for who in (f"guest {guest.id}", guest.device, guest.network, "everyone"):
            self.db.execute(
                "INSERT INTO usage VALUES (?, ?, ?) "
                "ON CONFLICT DO UPDATE SET seconds = seconds + excluded.seconds",
                [who, self.today().isoformat(), seconds],
            )

    def left(self, guest: Guest) -> float:
        """Seconds this guest can still talk today."""
        own = max(self._used(f"guest {guest.id}"), self._used(guest.device))
        network = NETWORK_MINUTES * 60 - self._used(guest.network)
        return max(0.0, min(self.seconds_each - own, network, self.left_for_everyone()))

    def left_for_everyone(self) -> float:
        return max(0.0, self.seconds_total - self._used("everyone"))

    def notes(self, guest: Guest) -> "GuestNotes":
        return GuestNotes(self.db, guest)

    def _used(self, who: str) -> float:
        row = self.db.execute(
            "SELECT seconds FROM usage WHERE who = ? AND day = ?", [who, self.today().isoformat()]
        ).fetchone()
        return row[0] if row else 0.0

    def _hash(self, *parts: str) -> str:
        """Addresses and devices are only ever stored in this form."""
        return hmac.new(self.key, "\0".join(parts).encode(), hashlib.sha256).hexdigest()


class GuestNotes:
    """What WingMan remembers about one guest."""

    def __init__(self, db: sqlite3.Connection, guest: Guest) -> None:
        self.db = db
        self.guest = guest

    def read(self) -> str:
        row = self.db.execute("SELECT notes FROM guests WHERE id = ?", [self.guest.id]).fetchone()
        return f"- They go by {self.guest.name}\n{row[0] if row else ''}".strip()

    def write(self, notes: str) -> None:
        self.db.execute("UPDATE guests SET notes = ? WHERE id = ?", [notes, self.guest.id])


def clean_name(name: str) -> str:
    """Names are spoken and shown to Claude, so keep them to something name-like."""
    name = "".join(c for c in name if c.isalnum() or c in " -'.")
    return re.sub(r"\s+", " ", name).strip()[:24].strip() or "friend"


def _network(address: str) -> str:
    """One home or phone gets a whole block of IPv6 addresses, so count the block."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return "unknown"
    return str(ipaddress.ip_network((ip, 64), strict=False)) if ip.version == 6 else str(ip)
