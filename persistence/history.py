"""SQLite persistence for debate metadata, messages, scores, concessions.

LangGraph stores the full graph state in a separate checkpointer database. This
module stores queryable, user-facing records and survives restarts.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.exceptions import DebateNotFoundError

SCHEMA = """
CREATE TABLE IF NOT EXISTS debates (
    id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    user_position TEXT NOT NULL,
    ai_position TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    round_number INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL DEFAULT '',
    state_json TEXT NOT NULL DEFAULT '{}',
    report_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    debate_id TEXT NOT NULL REFERENCES debates(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    round_number INTEGER NOT NULL DEFAULT 0,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    debate_id TEXT NOT NULL REFERENCES debates(id) ON DELETE CASCADE,
    evaluation_data TEXT NOT NULL,
    round_number INTEGER NOT NULL DEFAULT 0,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS concessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    debate_id TEXT NOT NULL REFERENCES debates(id) ON DELETE CASCADE,
    side TEXT NOT NULL,
    point TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    round_number INTEGER NOT NULL DEFAULT 0,
    timestamp TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_debates_updated ON debates(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_messages_debate ON messages(debate_id, id);
CREATE INDEX IF NOT EXISTS idx_evaluations_debate ON evaluations(debate_id, round_number);
CREATE INDEX IF NOT EXISTS idx_concessions_debate ON concessions(debate_id, id);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


@dataclass
class DebateRecord:
    id: str
    topic: str
    user_position: str
    ai_position: str
    mode: str
    status: str
    round_number: int
    summary: str
    state_json: str
    report_json: str | None
    created_at: str
    updated_at: str

    @property
    def report(self) -> dict | None:
        if not self.report_json:
            return None
        try:
            return json.loads(self.report_json)
        except json.JSONDecodeError:
            return None

    @property
    def state(self) -> dict:
        try:
            return json.loads(self.state_json or "{}")
        except json.JSONDecodeError:
            return {}


@dataclass
class MessageRecord:
    id: int
    debate_id: str
    role: str
    content: str
    round_number: int
    timestamp: str


@dataclass
class EvaluationRecord:
    id: int
    debate_id: str
    data: dict
    round_number: int
    timestamp: str


@dataclass
class ConcessionRow:
    id: int
    debate_id: str
    side: str
    point: str
    reason: str
    round_number: int
    timestamp: str


class DebateRepository:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA synchronous = NORMAL")
        self.initialize()

    def initialize(self) -> None:
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # -- debates ---------------------------------------------------------
    def create_debate(
        self,
        *,
        debate_id: str,
        topic: str,
        user_position: str,
        ai_position: str,
        mode: str,
        opening_statement: str = "",
        state: dict | None = None,
    ) -> DebateRecord:
        now = utc_now()
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO debates
                (id, topic, user_position, ai_position, mode, status, round_number,
                 summary, state_json, report_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 'active', 0, '', ?, NULL, ?, ?)
                """,
                (
                    debate_id,
                    topic,
                    user_position,
                    ai_position,
                    mode,
                    json.dumps(state or {}, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            if opening_statement:
                self.conn.execute(
                    """
                    INSERT INTO messages (debate_id, role, content, round_number, timestamp)
                    VALUES (?, 'assistant', ?, 0, ?)
                    """,
                    (debate_id, opening_statement, now),
                )
        record = self.get_debate(debate_id)
        assert record is not None
        return record

    def get_debate(self, debate_id: str) -> DebateRecord | None:
        row = self.conn.execute(
            "SELECT * FROM debates WHERE id = ?", (debate_id,)
        ).fetchone()
        return self._debate_from_row(row) if row else None

    def require_debate(self, debate_id: str) -> DebateRecord:
        record = self.get_debate(debate_id)
        if record is None:
            raise DebateNotFoundError(
                f"No debate found with id '{debate_id}'.",
                hint="Open Debate History to see saved ids.",
            )
        return record

    def list_debates(self, limit: int = 50, status: str | None = None) -> list[DebateRecord]:
        if status:
            rows = self.conn.execute(
                "SELECT * FROM debates WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM debates ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._debate_from_row(row) for row in rows]

    def count_debates(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS n FROM debates").fetchone()
        return int(row["n"]) if row else 0

    def update_debate(self, debate_id: str, **fields: Any) -> None:
        allowed = {
            "topic",
            "user_position",
            "ai_position",
            "mode",
            "status",
            "round_number",
            "summary",
            "state_json",
            "report_json",
        }
        updates = {key: value for key, value in fields.items() if key in allowed}
        if not updates:
            return
        if "status" in updates and hasattr(updates["status"], "value"):
            updates["status"] = updates["status"].value
        if "mode" in updates and hasattr(updates["mode"], "value"):
            updates["mode"] = updates["mode"].value
        if "state_json" in updates and not isinstance(updates["state_json"], str):
            updates["state_json"] = json.dumps(updates["state_json"], ensure_ascii=False)
        assignments = ", ".join(f"{key} = ?" for key in updates)
        values = list(updates.values()) + [utc_now(), debate_id]
        with self.conn:
            self.conn.execute(
                f"UPDATE debates SET {assignments}, updated_at = ? WHERE id = ?", values
            )

    def delete_debate(self, debate_id: str) -> bool:
        with self.conn:
            cursor = self.conn.execute("DELETE FROM debates WHERE id = ?", (debate_id,))
        return cursor.rowcount > 0

    # -- messages --------------------------------------------------------
    def add_message(
        self,
        debate_id: str,
        role: str,
        content: str,
        round_number: int = 0,
    ) -> int:
        with self.conn:
            cursor = self.conn.execute(
                """
                INSERT INTO messages (debate_id, role, content, round_number, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (debate_id, role, content, round_number, utc_now()),
            )
        return int(cursor.lastrowid or 0)

    def get_messages(self, debate_id: str) -> list[MessageRecord]:
        rows = self.conn.execute(
            "SELECT * FROM messages WHERE debate_id = ? ORDER BY id ASC", (debate_id,)
        ).fetchall()
        return [
            MessageRecord(
                id=row["id"],
                debate_id=row["debate_id"],
                role=row["role"],
                content=row["content"],
                round_number=row["round_number"],
                timestamp=row["timestamp"],
            )
            for row in rows
        ]

    def message_count(self, debate_id: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM messages WHERE debate_id = ?", (debate_id,)
        ).fetchone()
        return int(row["n"]) if row else 0

    # -- evaluations -----------------------------------------------------
    def add_evaluation(self, debate_id: str, data: dict, round_number: int = 0) -> int:
        with self.conn:
            cursor = self.conn.execute(
                """
                INSERT INTO evaluations (debate_id, evaluation_data, round_number, timestamp)
                VALUES (?, ?, ?, ?)
                """,
                (debate_id, json.dumps(data, ensure_ascii=False), round_number, utc_now()),
            )
        return int(cursor.lastrowid or 0)

    def get_evaluations(self, debate_id: str) -> list[EvaluationRecord]:
        rows = self.conn.execute(
            "SELECT * FROM evaluations WHERE debate_id = ? ORDER BY id ASC", (debate_id,)
        ).fetchall()
        records: list[EvaluationRecord] = []
        for row in rows:
            try:
                data = json.loads(row["evaluation_data"])
            except json.JSONDecodeError:
                continue
            records.append(
                EvaluationRecord(
                    id=row["id"],
                    debate_id=row["debate_id"],
                    data=data,
                    round_number=row["round_number"],
                    timestamp=row["timestamp"],
                )
            )
        return records

    def latest_evaluation(self, debate_id: str) -> EvaluationRecord | None:
        rows = self.get_evaluations(debate_id)
        return rows[-1] if rows else None

    # -- concessions -----------------------------------------------------
    def add_concession(
        self,
        debate_id: str,
        side: str,
        point: str,
        reason: str = "",
        round_number: int = 0,
    ) -> int:
        with self.conn:
            cursor = self.conn.execute(
                """
                INSERT INTO concessions
                (debate_id, side, point, reason, round_number, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (debate_id, side, point, reason, round_number, utc_now()),
            )
        return int(cursor.lastrowid or 0)

    def get_concessions(self, debate_id: str) -> list[ConcessionRow]:
        rows = self.conn.execute(
            "SELECT * FROM concessions WHERE debate_id = ? ORDER BY id ASC", (debate_id,)
        ).fetchall()
        return [
            ConcessionRow(
                id=row["id"],
                debate_id=row["debate_id"],
                side=row["side"],
                point=row["point"],
                reason=row["reason"],
                round_number=row["round_number"],
                timestamp=row["timestamp"],
            )
            for row in rows
        ]

    # -- report ----------------------------------------------------------
    def save_report(self, debate_id: str, report: dict) -> None:
        self.update_debate(debate_id, report_json=json.dumps(report, ensure_ascii=False))
        with self.conn:
            self.conn.execute(
                "INSERT INTO evaluations (debate_id, evaluation_data, round_number, timestamp) "
                "VALUES (?, ?, 0, ?)",
                (
                    debate_id,
                    json.dumps({"kind": "final_report", **report}, ensure_ascii=False),
                    utc_now(),
                ),
            )

    def get_report(self, debate_id: str) -> dict | None:
        record = self.get_debate(debate_id)
        return record.report if record else None

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _debate_from_row(row: sqlite3.Row) -> DebateRecord:
        return DebateRecord(
            id=row["id"],
            topic=row["topic"],
            user_position=row["user_position"],
            ai_position=row["ai_position"],
            mode=row["mode"],
            status=row["status"],
            round_number=row["round_number"],
            summary=row["summary"],
            state_json=row["state_json"],
            report_json=row["report_json"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
