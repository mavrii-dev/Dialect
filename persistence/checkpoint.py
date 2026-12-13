"""Durable LangGraph checkpointer handling."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver


@dataclass
class CheckpointStore:
    saver: SqliteSaver
    conn: sqlite3.Connection

    @classmethod
    def open(cls, path: Path | str) -> "CheckpointStore":
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(target), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        saver = SqliteSaver(conn)
        saver.setup()
        return cls(saver=saver, conn=conn)

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:  # pragma: no cover - already closed
            pass
