"""Episodic, semantic, and procedural memory with a local cosine index.

Retrieval only adds context to a prompt. It does not change model weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from app.core.database import Database
from app.core.errors import NotFound
from app.memory.embeddings import Embedder

CATEGORIES = {"episodic", "semantic", "procedural"}


@dataclass
class MemoryHit:
    id: str
    category: str
    content: str
    score: float
    status: str


class MemoryStore:
    def __init__(
        self,
        database: Database,
        embedder: Embedder,
        similarity_threshold: float = 0.35,
        contradiction_threshold: float = 0.92,
    ):
        self.database = database
        self.embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.contradiction_threshold = contradiction_threshold

    def add(
        self,
        category: str,
        content: str,
        source: str | None = None,
        confirm_replace_id: str | None = None,
    ) -> dict:
        if category not in CATEGORIES:
            raise ValueError(f"Unknown memory category: {category}")
        content = content.strip()
        if not content:
            raise ValueError("Memory content is empty")

        if confirm_replace_id:
            existing = self.database.get_memory(confirm_replace_id)
            if existing is None:
                raise NotFound(f"Memory not found: {confirm_replace_id}")
            self.database.set_memory_status(confirm_replace_id, "replaced")

        vector = self.embedder.encode([content])[0]
        conflict = self._find_conflict(category, content, vector)
        status = "active"
        clarification = None
        if conflict is not None and not confirm_replace_id:
            status = "pending_clarification"
            contradiction_id = self.database.add_contradiction(
                memory_id="pending",
                other_memory_id=conflict.id,
                reason="New semantic memory is similar to an existing one but the text differs.",
            )
            clarification = {
                "contradiction_id": contradiction_id,
                "conflicts_with": conflict.id,
                "existing_content": conflict.content,
                "message": (
                    "This conflicts with an existing semantic memory. "
                    "It was stored as pending and will not be retrieved or trained. "
                    "Resend with confirm_replace_id to replace the older memory, or delete one of them."
                ),
            }

        memory_id = self.database.add_memory(
            category=category,
            content=content,
            embedding=_pack(vector),
            source=source,
            status=status,
        )
        if clarification is not None:
            self.database._execute(
                "UPDATE contradictions SET memory_id = ? WHERE id = ?",
                (memory_id, clarification["contradiction_id"]),
            )
        return {
            "id": memory_id,
            "category": category,
            "content": content,
            "status": status,
            "clarification": clarification,
        }

    def search(self, query: str, k: int = 4, category: str | None = None) -> list[MemoryHit]:
        query_vector = self.embedder.encode([query])[0]
        hits: list[MemoryHit] = []
        for row in self.database.list_memories(category=category, status="active"):
            blob = row.get("embedding")
            if not blob:
                continue
            vector = _unpack(blob)
            if vector.shape != query_vector.shape:
                continue
            score = float(np.dot(query_vector, vector))
            if score < self.similarity_threshold:
                continue
            hits.append(
                MemoryHit(
                    id=row["id"],
                    category=row["category"],
                    content=row["content"],
                    score=score,
                    status=row["status"],
                )
            )
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:k]

    def delete(self, memory_id: str) -> None:
        if self.database.get_memory(memory_id) is None:
            raise NotFound(f"Memory not found: {memory_id}")
        self.database.set_memory_status(memory_id, "deleted")

    def list(self, category: str | None = None, status: str | None = None) -> list[dict]:
        rows = self.database.list_memories(category=category, status=status)
        public = []
        for row in rows:
            public.append(
                {
                    "id": row["id"],
                    "category": row["category"],
                    "content": row["content"],
                    "source": row["source"],
                    "status": row["status"],
                    "created_at": row["created_at"],
                }
            )
        return public

    def _find_conflict(self, category: str, content: str, vector: np.ndarray) -> MemoryHit | None:
        if category != "semantic":
            return None
        best: MemoryHit | None = None
        for row in self.database.list_memories(category="semantic", status="active"):
            blob = row.get("embedding")
            if not blob:
                continue
            other = _unpack(blob)
            if other.shape != vector.shape:
                continue
            score = float(np.dot(vector, other))
            if score < self.contradiction_threshold:
                continue
            if _near_duplicate(content, row["content"]):
                continue
            hit = MemoryHit(row["id"], row["category"], row["content"], score, row["status"])
            if best is None or hit.score > best.score:
                best = hit
        return best


def _near_duplicate(left: str, right: str) -> bool:
    if left.strip().lower() == right.strip().lower():
        return True
    return SequenceMatcher(None, left.lower(), right.lower()).ratio() >= 0.92


def _pack(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def _unpack(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()
