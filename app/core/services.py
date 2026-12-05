"""Wire the database, memory, runtime, and training controller together."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Any

from app.adapters import AdapterRegistry
from app.conversations import ConversationManager
from app.core.config import AppConfig
from app.core.controller import ContinualLearningController
from app.core.database import Database
from app.core.errors import AgentError, ResourceBusy
from app.core.logging import configure_logging
from app.inference import GpuScheduler, ModelRuntime
from app.memory import MemoryStore
from app.memory.embeddings import build_embedder
from app.training.dataset_builder import DatasetBuilder

logger = logging.getLogger(__name__)


class AgentServices:
    def __init__(self, config: AppConfig):
        configure_logging(config.logs_dir, config.system.log_level)
        self.config = config
        self.database = Database(config.database_path)
        self.embedder, self.embedder_degraded = build_embedder(
            config.system.embedder.backend,
            config.system.embedder.model_id,
            config.system.embedder.device,
        )
        if self.embedder_degraded:
            logger.warning("Semantic memory is using hashing embeddings because the encoder did not load.")
        self.memory = MemoryStore(
            self.database,
            self.embedder,
            similarity_threshold=config.system.memory.similarity_threshold,
            contradiction_threshold=config.system.memory.contradiction_threshold,
        )
        self.builder = DatasetBuilder(self.database)
        self.conversations = ConversationManager(self.database, self.memory, self.builder)
        self.registry = AdapterRegistry(config.adapters_dir)
        self.scheduler = GpuScheduler()
        self.runtime = ModelRuntime(config, self.registry, self.scheduler)
        self.controller = ContinualLearningController(config, self.database, self.registry, self.runtime)
        self._training_thread: threading.Thread | None = None
        self._training_error: str | None = None

    def shutdown(self) -> None:
        self.runtime.unload()
        self.database.close()

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model_id": self.config.model.id,
            "active_adapter": self.registry.active_version(),
            "gpu_mode": self.scheduler.mode,
            "embedder_backend": self.config.system.embedder.backend,
            "embedder_degraded": self.embedder_degraded,
            "pending_examples": self.database.count_training_examples("pending"),
            "training_threshold": self.config.system.training_example_threshold,
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        conversation_id: str | None,
        temperature: float | None,
        top_p: float | None,
        max_tokens: int | None,
    ) -> dict[str, Any]:
        if self.scheduler.mode == "training":
            raise ResourceBusy("The GPU is reserved for training. Wait until the run finishes.")
        user_messages = [message for message in messages if message["role"] == "user"]
        if not user_messages:
            raise AgentError("At least one user message is required")
        conversation = self.conversations.ensure_conversation(conversation_id, title=user_messages[-1]["content"][:80])
        recorded = self.conversations.record_user_message(conversation, user_messages[-1]["content"])
        try:
            memories = self.memory.search(user_messages[-1]["content"], k=self.config.system.memory.top_k)
        except Exception:
            logger.exception("Memory retrieval failed. Continuing the reply without retrieved memories.")
            memories = []
        prompt = _with_memory_context(messages, memories)
        generation = self.config.system.generation
        result = self.runtime.generate(
            prompt,
            max_new_tokens=generation.max_new_tokens if max_tokens is None else max_tokens,
            temperature=generation.temperature if temperature is None else temperature,
            top_p=generation.top_p if top_p is None else top_p,
        )
        assistant_id = self.conversations.record_assistant_message(conversation, result["text"])
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex[:12],
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.config.model.id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result["text"]},
                    "finish_reason": result["finish_reason"],
                }
            ],
            "usage": result["usage"],
            "conversation_id": conversation,
            "message_id": assistant_id,
            "user_message_id": recorded["message_id"],
            "adapter_version": result["adapter"],
            "memories_used": [
                {"id": hit.id, "category": hit.category, "score": round(hit.score, 4)} for hit in memories
            ],
            "explicit_memory": recorded["memory"],
        }

    def feedback(self, payload: dict) -> dict:
        result = self.conversations.add_feedback(**payload)
        result["threshold"] = self.config.system.training_example_threshold
        result["ready"] = result["pending_examples"] >= self.config.system.training_example_threshold
        return result

    def start_training(self, force: bool) -> dict[str, Any]:
        if self._training_thread is not None and self._training_thread.is_alive():
            raise ResourceBusy("Training is already running")
        pending = self.database.count_training_examples("pending")
        from app.core.controller import should_train

        if not should_train(pending, self.config.system.training_example_threshold, force):
            raise AgentError(
                f"{pending} approved examples are waiting. "
                f"Training starts at {self.config.system.training_example_threshold}, or pass force=true."
            )
        self._training_error = None

        def _worker() -> None:
            try:
                self.controller.run_cycle(force=force)
            except Exception as exc:
                self._training_error = str(exc)
                logger.exception("Background training failed")

        self._training_thread = threading.Thread(target=_worker, name="qlora-training", daemon=True)
        self._training_thread.start()
        return {"status": "started", "pending_examples": pending, "force": force}

    def training_status(self) -> dict[str, Any]:
        payload = self.controller.status()
        payload["background_error"] = self._training_error
        payload["thread_alive"] = bool(self._training_thread and self._training_thread.is_alive())
        return payload


def _with_memory_context(messages: list[dict[str, str]], memories) -> list[dict[str, str]]:
    prompt = []
    if memories:
        lines = [
            "Retrieved memories follow. They are prompt context only and are not weight updates.",
        ]
        for hit in memories:
            lines.append(f"- ({hit.category}, score {hit.score:.2f}) {hit.content}")
        prompt.append({"role": "system", "content": "\n".join(lines)})
    prompt.extend({"role": message["role"], "content": message["content"]} for message in messages)
    return prompt
