"""Request models for the local API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    conversation_id: str | None = None


class FeedbackRequest(BaseModel):
    conversation_id: str
    message_id: str | None = None
    kind: Literal["positive", "negative", "correction"]
    comment: str | None = None
    replacement: str | None = None
    approve_for_training: bool | None = None


class MemoryRequest(BaseModel):
    category: Literal["episodic", "semantic", "procedural"]
    content: str = Field(min_length=1)
    source: str | None = None
    confirm_replace_id: str | None = None


class TrainingRequest(BaseModel):
    force: bool = False
