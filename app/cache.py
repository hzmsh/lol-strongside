"""Local SQLite cache to minimize Riot API calls and avoid rate limits."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from app.config import DATA_DIR, DB_PATH


class LocalCache:
    """Lightweight persistent SQLite cache for Riot matches, accounts, and Data Dragon."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS matches (
                    match_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    fetched_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS accounts (
                    cache_key TEXT PRIMARY KEY,
                    puuid TEXT NOT NULL,
                    game_name TEXT NOT NULL,
                    tag_line TEXT NOT NULL,
                    fetched_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS kv_store (
                    key TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    expires_at REAL NOT NULL
                );
                """
            )

    def get_match(self, match_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload FROM matches WHERE match_id = ?", (match_id,)
            ).fetchone()
            if not row:
                return None
            return json.loads(row[0])

    def set_match(self, match_id: str, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, separators=(",", ":"))
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO matches (match_id, payload, fetched_at) VALUES (?, ?, ?)",
                (match_id, raw, time.time()),
            )

    def get_account(self, region: str, game_name: str, tag_line: str, ttl_sec: float = 86400 * 7) -> dict[str, str] | None:
        key = f"{region.lower()}:{game_name.lower()}#{tag_line.lower()}"
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT puuid, game_name, tag_line, fetched_at FROM accounts WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None
            if time.time() - row[3] > ttl_sec:
                return None
            return {"puuid": row[0], "gameName": row[1], "tagLine": row[2]}

    def set_account(self, region: str, puuid: str, game_name: str, tag_line: str) -> None:
        key = f"{region.lower()}:{game_name.lower()}#{tag_line.lower()}"
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO accounts (cache_key, puuid, game_name, tag_line, fetched_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key, puuid, game_name, tag_line, time.time()),
            )

    def get_kv(self, key: str) -> Any | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload, expires_at FROM kv_store WHERE key = ?", (key,)
            ).fetchone()
            if not row:
                return None
            if time.time() > row[1]:
                return None
            return json.loads(row[0])

    def set_kv(self, key: str, value: Any, ttl_sec: float = 86400) -> None:
        raw = json.dumps(value, separators=(",", ":"))
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO kv_store (key, payload, expires_at) VALUES (?, ?, ?)",
                (key, raw, time.time() + ttl_sec),
            )

    def stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            match_count = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
            account_count = conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]
        size_kb = round(self.db_path.stat().st_size / 1024, 1) if self.db_path.exists() else 0.0
        return {
            "cached_matches": match_count,
            "cached_accounts": account_count,
            "db_size_kb": size_kb,
        }

    def clear_accounts(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM accounts")

    def clear_matches(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM matches")
            conn.execute("DELETE FROM accounts")
