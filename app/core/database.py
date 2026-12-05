"""SQLite persistence for conversations, memory, and training examples.

One database file keeps feedback and the training row it creates in one transaction.
Memory rows and LoRA weights are different stores. This file never writes adapter tensors.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
);
CREATE TABLE IF NOT EXISTS feedback (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    message_id TEXT,
    kind TEXT NOT NULL,
    comment TEXT,
    replacement TEXT,
    approve_for_training INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding BLOB,
    source TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS training_examples (
    id TEXT PRIMARY KEY,
    messages_json TEXT NOT NULL,
    source TEXT NOT NULL,
    quality TEXT NOT NULL,
    created_at TEXT NOT NULL,
    training_status TEXT NOT NULL,
    dataset_version TEXT,
    content_hash TEXT NOT NULL UNIQUE,
    conversation_id TEXT,
    sensitive INTEGER NOT NULL DEFAULT 0,
    rejection_reason TEXT
);
CREATE TABLE IF NOT EXISTS training_runs (
    id TEXT PRIMARY KEY,
    started_at TEXT,
    finished_at TEXT,
    status TEXT,
    parent_adapter TEXT,
    candidate_adapter TEXT,
    dataset_version TEXT,
    accepted INTEGER,
    report_json TEXT
);
CREATE TABLE IF NOT EXISTS contradictions (
    id TEXT PRIMARY KEY,
    memory_id TEXT,
    other_memory_id TEXT,
    reason TEXT,
    status TEXT,
    created_at TEXT
);
"""


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cursor = self._conn.execute(sql, params)
            self._conn.commit()
            return cursor

    def create_conversation(self, title: str | None = None) -> str:
        conversation_id = new_id("conv")
        now = utc_now()
        self._execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (conversation_id, title, now, now),
        )
        return conversation_id

    def touch_conversation(self, conversation_id: str) -> None:
        self._execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (utc_now(), conversation_id),
        )

    def conversation_exists(self, conversation_id: str) -> bool:
        row = self._execute(
            "SELECT 1 FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
        return row is not None

    def add_message(self, conversation_id: str, role: str, content: str) -> str:
        message_id = new_id("msg")
        self._execute(
            "INSERT INTO messages (id, conversation_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
            (message_id, conversation_id, role, content, utc_now()),
        )
        self.touch_conversation(conversation_id)
        return message_id

    def get_message(self, message_id: str) -> dict[str, Any] | None:
        row = self._execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
        return dict(row) if row else None

    def list_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        rows = self._execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at, rowid",
            (conversation_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def add_feedback(
        self,
        conversation_id: str,
        message_id: str | None,
        kind: str,
        comment: str | None,
        replacement: str | None,
        approve_for_training: bool,
    ) -> str:
        feedback_id = new_id("fb")
        self._execute(
            """
            INSERT INTO feedback (
                id, conversation_id, message_id, kind, comment, replacement,
                approve_for_training, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                feedback_id,
                conversation_id,
                message_id,
                kind,
                comment,
                replacement,
                1 if approve_for_training else 0,
                utc_now(),
            ),
        )
        return feedback_id

    def insert_training_example(
        self,
        messages: list[dict[str, str]],
        source: str,
        quality: str,
        training_status: str,
        content_hash: str,
        conversation_id: str | None,
        sensitive: bool,
        rejection_reason: str | None = None,
    ) -> str | None:
        example_id = new_id("ex")
        try:
            self._execute(
                """
                INSERT INTO training_examples (
                    id, messages_json, source, quality, created_at, training_status,
                    dataset_version, content_hash, conversation_id, sensitive, rejection_reason
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?)
                """,
                (
                    example_id,
                    json.dumps(messages, ensure_ascii=False),
                    source,
                    quality,
                    utc_now(),
                    training_status,
                    content_hash,
                    conversation_id,
                    1 if sensitive else 0,
                    rejection_reason,
                ),
            )
        except sqlite3.IntegrityError:
            return None
        return example_id

    def list_training_examples(self, status: str | None = None) -> list[dict[str, Any]]:
        if status is None:
            rows = self._execute(
                "SELECT * FROM training_examples ORDER BY created_at, rowid"
            ).fetchall()
        else:
            rows = self._execute(
                "SELECT * FROM training_examples WHERE training_status = ? ORDER BY created_at, rowid",
                (status,),
            ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item["messages"] = json.loads(item.pop("messages_json"))
            results.append(item)
        return results

    def count_training_examples(self, status: str) -> int:
        row = self._execute(
            "SELECT COUNT(*) AS n FROM training_examples WHERE training_status = ?",
            (status,),
        ).fetchone()
        return int(row["n"])

    def mark_examples_used(self, example_ids: list[str], dataset_version: str, status: str) -> None:
        with self._lock:
            for example_id in example_ids:
                self._conn.execute(
                    """
                    UPDATE training_examples
                    SET training_status = ?, dataset_version = ?
                    WHERE id = ?
                    """,
                    (status, dataset_version, example_id),
                )
            self._conn.commit()

    def add_memory(
        self,
        category: str,
        content: str,
        embedding: bytes | None,
        source: str | None,
        status: str,
    ) -> str:
        memory_id = new_id("mem")
        self._execute(
            """
            INSERT INTO memories (id, category, content, embedding, source, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (memory_id, category, content, embedding, source, status, utc_now()),
        )
        return memory_id

    def list_memories(self, category: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM memories WHERE 1=1"
        params: list[Any] = []
        if category:
            sql += " AND category = ?"
            params.append(category)
        if status:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY created_at, rowid"
        rows = self._execute(sql, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        row = self._execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return dict(row) if row else None

    def set_memory_status(self, memory_id: str, status: str) -> None:
        self._execute("UPDATE memories SET status = ? WHERE id = ?", (status, memory_id))

    def add_contradiction(self, memory_id: str, other_memory_id: str, reason: str) -> str:
        contradiction_id = new_id("con")
        self._execute(
            """
            INSERT INTO contradictions (id, memory_id, other_memory_id, reason, status, created_at)
            VALUES (?, ?, ?, ?, 'open', ?)
            """,
            (contradiction_id, memory_id, other_memory_id, reason, utc_now()),
        )
        return contradiction_id

    def list_contradictions(self, status: str = "open") -> list[dict[str, Any]]:
        rows = self._execute(
            "SELECT * FROM contradictions WHERE status = ? ORDER BY created_at",
            (status,),
        ).fetchall()
        return [dict(row) for row in rows]

    def create_run(self, parent_adapter: str | None) -> str:
        run_id = new_id("run")
        self._execute(
            """
            INSERT INTO training_runs (
                id, started_at, finished_at, status, parent_adapter, candidate_adapter,
                dataset_version, accepted, report_json
            ) VALUES (?, ?, NULL, 'running', ?, NULL, NULL, NULL, NULL)
            """,
            (run_id, utc_now(), parent_adapter),
        )
        return run_id

    def finish_run(
        self,
        run_id: str,
        status: str,
        candidate_adapter: str | None,
        dataset_version: str | None,
        accepted: bool | None,
        report: dict[str, Any],
    ) -> None:
        self._execute(
            """
            UPDATE training_runs
            SET finished_at = ?, status = ?, candidate_adapter = ?, dataset_version = ?,
                accepted = ?, report_json = ?
            WHERE id = ?
            """,
            (
                utc_now(),
                status,
                candidate_adapter,
                dataset_version,
                None if accepted is None else int(accepted),
                json.dumps(report, ensure_ascii=False),
                run_id,
            ),
        )

    def latest_run(self) -> dict[str, Any] | None:
        row = self._execute(
            "SELECT * FROM training_runs ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        item = dict(row)
        if item.get("report_json"):
            item["report"] = json.loads(item["report_json"])
        return item
