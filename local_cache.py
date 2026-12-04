"""Small expiring disk cache for successful public routing/place responses.

This stores road estimates and amenity records, never charger availability or
live prices. Failure to read/write the cache leaves normal network lookup intact.
"""
from contextlib import closing
import json
import math
import sqlite3
import time
from pathlib import Path


class LocalCache:
    def __init__(self, path):
        self.path = Path(path)

    def get(self, kind, key, ttl):
        record = self.get_record(kind, key, ttl)
        return None if record is None else record["value"]

    def get_record(self, kind, key, ttl=None):
        """Read a response and its original retrieval time.

        Normal callers use get with a required TTL. Only callers with an explicit
        stale-data policy should read metadata with a longer TTL or no expiry.
        """
        if not self.path.exists():
            return None
        try:
            with closing(sqlite3.connect(
                self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2
            )) as connection:
                row = connection.execute(
                    "SELECT payload, saved_at FROM responses WHERE kind=? AND lookup_key=?",
                    (kind, json.dumps(key, separators=(",", ":"))),
                ).fetchone()
            if row is None:
                return None
            saved_at = float(row[1])
            if not math.isfinite(saved_at) or saved_at < 0:
                return None
            if ttl is not None and time.time() - saved_at >= ttl:
                return None
            return {"value": json.loads(row[0]), "saved_at": saved_at}
        except (OSError, sqlite3.Error, TypeError, ValueError, OverflowError):
            return None

    def delete(self, kind, key):
        """Clear a retry cooldown after a successful refresh."""
        if not self.path.exists():
            return
        try:
            with closing(sqlite3.connect(self.path, timeout=2)) as connection:
                connection.execute(
                    "DELETE FROM responses WHERE kind=? AND lookup_key=?",
                    (kind, json.dumps(key, separators=(",", ":"))),
                )
                connection.commit()
        except (OSError, sqlite3.Error, TypeError, ValueError):
            pass

    def put(self, kind, key, value):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=2)) as connection:
                connection.execute("CREATE TABLE IF NOT EXISTS responses ("
                    "kind TEXT, lookup_key TEXT, payload TEXT, saved_at REAL, "
                    "PRIMARY KEY (kind, lookup_key))")
                connection.execute("INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?)",
                    (kind, json.dumps(key, separators=(",", ":")),
                     json.dumps(value, allow_nan=False), time.time()))
                connection.commit()
        except (OSError, sqlite3.Error, TypeError, ValueError):
            pass
