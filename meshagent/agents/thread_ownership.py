"""Durable ownership records for repositories with local persistent storage."""

import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path


class SqliteThreadOwnership:
    """Write-once ownership, independent of mutable thread names and transcripts.

    Keep this database on persistent, agent-private storage. The supervisor may
    claim ownerless legacy history on explicit open/resume; deleting a transcript
    never makes its ID available for reassignment.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        connection = sqlite3.connect(self.path)
        connection.execute(
            "CREATE TABLE IF NOT EXISTS thread_owners "
            "(path TEXT PRIMARY KEY NOT NULL, owner_id TEXT NOT NULL)"
        )
        return connection

    async def get_thread_owner(self, *, path: str) -> str | None:
        def read() -> str | None:
            with closing(self._connect()) as connection:
                row = connection.execute(
                    "SELECT owner_id FROM thread_owners WHERE path = ?", (path,)
                ).fetchone()
                return row[0] if row else None

        return await asyncio.to_thread(read)

    async def claim_thread_owner(self, *, path: str, owner_id: str) -> None:
        if not owner_id or not path:
            raise ValueError("thread path and owner ID are required")

        def claim() -> None:
            with closing(self._connect()) as connection, connection:
                connection.execute(
                    "INSERT INTO thread_owners (path, owner_id) VALUES (?, ?)",
                    (path, owner_id),
                )

        await asyncio.to_thread(claim)
