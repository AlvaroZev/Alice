"""Turn approved feedback into a validated supervised-fine-tuning dataset.

Raw transcripts are not training data. Only examples that passed selection, deduplication,
and the secret filter are written. Held-out rows stay out of the gradient update.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from app.core.database import Database

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)\b(password|passwd|api[_-]?key|secret|access[_-]?token)\b\s*[:=]\s*\S+"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-\._~\+/]{12,}"),
    re.compile(r"\b(?:\d{4}[ -]){3}\d{4}\b"),
]


def contains_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def content_hash(messages: list[dict]) -> str:
    payload = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_messages(messages: list[dict]) -> None:
    if len(messages) < 2:
        raise ValueError("A training example needs at least a user turn and an assistant turn")
    roles = [item.get("role") for item in messages]
    if roles[0] not in {"system", "user"} or roles[-1] != "assistant":
        raise ValueError("Training messages must end with an assistant turn")
    for item in messages:
        if item.get("role") not in {"system", "user", "assistant"}:
            raise ValueError(f"Unsupported role: {item.get('role')}")
        if not str(item.get("content", "")).strip():
            raise ValueError("Training messages cannot be empty")


class DatasetBuilder:
    def __init__(self, database: Database):
        self.database = database

    def add_example(
        self,
        messages: list[dict[str, str]],
        source: str,
        quality: str,
        conversation_id: str | None = None,
    ) -> dict:
        validate_messages(messages)
        text = "\n".join(item["content"] for item in messages)
        sensitive = contains_secret(text)
        if sensitive:
            quality = "rejected"
            status = "excluded"
            reason = "sensitive_data"
        elif quality == "approved":
            status = "pending"
            reason = None
        else:
            status = "excluded"
            reason = "not_approved"
        digest = content_hash(messages)
        example_id = self.database.insert_training_example(
            messages=messages,
            source=source,
            quality=quality,
            training_status=status,
            content_hash=digest,
            conversation_id=conversation_id,
            sensitive=sensitive,
            rejection_reason=reason,
        )
        return {
            "id": example_id,
            "duplicate": example_id is None,
            "quality": quality,
            "training_status": status,
            "sensitive": sensitive,
            "content_hash": digest,
        }

    def pending(self) -> list[dict]:
        return self.database.list_training_examples("pending")

    def historical(self) -> list[dict]:
        return [
            row
            for row in self.database.list_training_examples("used")
            if row["quality"] == "approved" and not row["sensitive"]
        ]


def mix_replay(
    recent: list[dict],
    historical: list[dict],
    replay_ratio: float,
    max_examples: int,
) -> list[dict]:
    """Mix new approved rows with a deterministic spread of older rows."""
    if not recent:
        return []
    ratio = min(max(replay_ratio, 0.0), 0.8)
    history_slots = int(round(len(recent) * ratio))
    chosen_history = _spread(historical, history_slots)
    combined = list(recent) + chosen_history
    if len(combined) > max_examples:
        keep_recent = min(len(recent), max_examples)
        room = max_examples - keep_recent
        combined = list(recent[:keep_recent]) + _spread(chosen_history, room)
    return combined


def split_train_val(examples: list[dict], val_ratio: float) -> tuple[list[dict], list[dict]]:
    if len(examples) < 4 or val_ratio <= 0:
        return list(examples), []
    val_count = max(1, int(round(len(examples) * val_ratio)))
    val_count = min(val_count, len(examples) // 4 or 1)
    if len(examples) - val_count < 1:
        return list(examples), []
    step = max(1, len(examples) // val_count)
    val_indexes = set(range(step - 1, len(examples), step))
    while len(val_indexes) > val_count:
        val_indexes.pop()
    train = [item for index, item in enumerate(examples) if index not in val_indexes]
    validation = [item for index, item in enumerate(examples) if index in val_indexes]
    if not train:
        return list(examples), []
    return train, validation


def write_dataset(directory: Path, train: list[dict], validation: list[dict], manifest: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _write_jsonl(directory / "train.jsonl", train)
    _write_jsonl(directory / "val.jsonl", validation)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            payload = {
                "messages": row["messages"],
                "source": row.get("source"),
                "quality": row.get("quality"),
                "timestamp": row.get("created_at"),
                "training_status": row.get("training_status"),
                "id": row.get("id"),
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _spread(rows: list[dict], count: int) -> list[dict]:
    if count <= 0 or not rows:
        return []
    if len(rows) <= count:
        return list(rows)
    if count == 1:
        return [rows[len(rows) // 2]]
    picked = []
    for index in range(count):
        position = round(index * (len(rows) - 1) / (count - 1))
        picked.append(rows[position])
    return picked
