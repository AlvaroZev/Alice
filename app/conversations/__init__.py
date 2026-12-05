"""Conversation sessions, explicit feedback, and correction capture.

A user turn is not stored as a verified fact. Semantic memory is written only from an
explicit remember-request or from POST /memory.
"""

from __future__ import annotations

import re

from app.core.database import Database
from app.core.errors import AgentError, NotFound
from app.memory import MemoryStore
from app.training.dataset_builder import DatasetBuilder

_REMEMBER = re.compile(r"^\s*(please\s+)?remember(?:\s+that)?\s+(.+)$", re.IGNORECASE | re.DOTALL)
_PREFER = re.compile(r"^\s*(i prefer|always respond|from now on)\b\s*(.*)$", re.IGNORECASE | re.DOTALL)


class ConversationManager:
    def __init__(self, database: Database, memory: MemoryStore, builder: DatasetBuilder):
        self.database = database
        self.memory = memory
        self.builder = builder

    def ensure_conversation(self, conversation_id: str | None, title: str | None = None) -> str:
        if conversation_id is None:
            return self.database.create_conversation(title=title)
        if not self.database.conversation_exists(conversation_id):
            raise NotFound(f"Conversation not found: {conversation_id}")
        return conversation_id

    def record_user_message(self, conversation_id: str, content: str) -> dict:
        message_id = self.database.add_message(conversation_id, "user", content)
        captured = self._capture_explicit_memory(content, message_id)
        return {"message_id": message_id, "memory": captured}

    def record_assistant_message(self, conversation_id: str, content: str) -> str:
        return self.database.add_message(conversation_id, "assistant", content)

    def history(self, conversation_id: str) -> list[dict]:
        return [
            {"role": row["role"], "content": row["content"]}
            for row in self.database.list_messages(conversation_id)
        ]

    def add_feedback(
        self,
        conversation_id: str,
        message_id: str | None,
        kind: str,
        comment: str | None = None,
        replacement: str | None = None,
        approve_for_training: bool | None = None,
    ) -> dict:
        if kind not in {"positive", "negative", "correction"}:
            raise AgentError("kind must be positive, negative, or correction")
        if not self.database.conversation_exists(conversation_id):
            raise NotFound(f"Conversation not found: {conversation_id}")

        target = None
        if message_id is not None:
            target = self.database.get_message(message_id)
            if target is None or target["conversation_id"] != conversation_id:
                raise NotFound(f"Message not found in conversation: {message_id}")

        if kind == "correction" and not (replacement and replacement.strip()):
            raise AgentError("A correction requires a replacement answer")

        if approve_for_training is None:
            approve_for_training = kind in {"positive", "correction"}

        feedback_id = self.database.add_feedback(
            conversation_id=conversation_id,
            message_id=message_id,
            kind=kind,
            comment=comment,
            replacement=replacement,
            approve_for_training=bool(approve_for_training),
        )

        example = None
        if approve_for_training and target is not None and target["role"] == "assistant":
            pair = self._training_pair(conversation_id, target, replacement if kind == "correction" else None)
            if pair is not None:
                quality = "approved" if kind != "negative" else "rejected"
                example = self.builder.add_example(
                    messages=pair,
                    source="conversation_feedback",
                    quality=quality,
                    conversation_id=conversation_id,
                )
        elif kind == "negative" and target is not None and target["role"] == "assistant":
            pair = self._training_pair(conversation_id, target, None)
            if pair is not None:
                example = self.builder.add_example(
                    messages=pair,
                    source="conversation_feedback",
                    quality="rejected",
                    conversation_id=conversation_id,
                )

        return {
            "feedback_id": feedback_id,
            "training_example": example,
            "pending_examples": self.database.count_training_examples("pending"),
            "threshold": None,
        }

    def _training_pair(
        self,
        conversation_id: str,
        assistant_message: dict,
        replacement: str | None,
    ) -> list[dict[str, str]] | None:
        messages = self.database.list_messages(conversation_id)
        previous_user = None
        for row in messages:
            if row["id"] == assistant_message["id"]:
                break
            if row["role"] == "user":
                previous_user = row
        if previous_user is None:
            return None
        answer = replacement.strip() if replacement else assistant_message["content"]
        return [
            {"role": "user", "content": previous_user["content"]},
            {"role": "assistant", "content": answer},
        ]

    def _capture_explicit_memory(self, content: str, message_id: str) -> dict | None:
        remembered = _REMEMBER.match(content)
        if remembered:
            fact = remembered.group(2).strip()
            return self.memory.add("semantic", fact, source=message_id)
        preference = _PREFER.match(content)
        if preference:
            return self.memory.add("procedural", content.strip(), source=message_id)
        return None
