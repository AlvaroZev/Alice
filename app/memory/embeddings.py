"""Local text embeddings.

The transformer backend is a small encoder on CPU. It is not the chat model and it does not
update LoRA weights. Tests use the hashing backend so retrieval logic runs without a download.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Deterministic bag-of-tokens vectors. Useful for tests and as a reported fallback."""

    dim = 128

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for index, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vectors[index, bucket] += sign
            norm = float(np.linalg.norm(vectors[index]))
            if norm > 0:
                vectors[index] /= norm
        return vectors


class TransformerEmbedder:
    dim = 384

    def __init__(self, model_id: str, device: str = "cpu"):
        self.model_id = model_id
        self.device = device
        self._tokenizer = None
        self._model = None
        self._fallback: HashingEmbedder | None = None

    def _load(self) -> None:
        if self._model is not None or self._fallback is not None:
            return
        from app.core.env import configure_process_env

        configure_process_env()
        from transformers import AutoModel, AutoTokenizer

        logger.info("Loading embedding model %s on %s", self.model_id, self.device)
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self._model = AutoModel.from_pretrained(self.model_id)
        except Exception as exc:
            logger.warning(
                "Embedding model %s is unavailable (%s). Chat will continue with hashing vectors.",
                self.model_id,
                exc,
            )
            self._fallback = HashingEmbedder()
            return
        self._model.to(self.device)
        self._model.eval()

    def encode(self, texts: list[str]) -> np.ndarray:
        self._load()
        if self._fallback is not None:
            return self._fallback.encode(texts)
        import torch

        assert self._tokenizer is not None and self._model is not None
        batch = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        batch = {key: value.to(self.device) for key, value in batch.items()}
        with torch.no_grad():
            hidden = self._model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        summed = (hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        vectors = torch.nn.functional.normalize(summed / counts, p=2, dim=1)
        array = vectors.detach().cpu().numpy().astype(np.float32)
        self.dim = int(array.shape[1])
        return array


def build_embedder(backend: str, model_id: str, device: str = "cpu") -> tuple[Embedder, bool]:
    """Return an embedder and whether the requested backend was degraded."""
    if backend == "hashing":
        return HashingEmbedder(), False
    try:
        return TransformerEmbedder(model_id, device), False
    except Exception as exc:
        logger.warning("Embedding model unavailable (%s). Falling back to hashing vectors.", exc)
        return HashingEmbedder(), True
