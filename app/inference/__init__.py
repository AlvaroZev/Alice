"""Frozen-base generation. Adapter load and unload go through this runtime.

Training uses its own short-lived model in app.training.engine and must unload this one first.
"""

from __future__ import annotations

import gc
import logging
import threading
from pathlib import Path
from typing import Any

from app.adapters import AdapterRegistry
from app.core.config import AppConfig
from app.core.env import configure_process_env
from app.core.errors import AgentError, InsufficientVRAM, ResourceBusy
from app.hardware import query_gpu

logger = logging.getLogger(__name__)
configure_process_env()


class GpuScheduler:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.mode = "idle"
        self.stop_training = threading.Event()


class ModelRuntime:
    def __init__(self, config: AppConfig, registry: AdapterRegistry, scheduler: GpuScheduler):
        self.config = config
        self.registry = registry
        self.scheduler = scheduler
        self.model = None
        self.tokenizer = None
        self.loaded_adapter: str | None = None

    def status(self) -> dict[str, Any]:
        gpu = query_gpu()
        return {
            "model_id": self.config.model.id,
            "quantization": self.config.model.quantization,
            "loaded": self.model is not None,
            "loaded_adapter": self.loaded_adapter,
            "active_adapter": self.registry.active_version(),
            "gpu_mode": self.scheduler.mode,
            "gpu": None if gpu is None else gpu.__dict__,
            "torch": _torch_status() if self.model is not None or _torch_imported() else {"imported": False},
        }

    def ensure_loaded(self, adapter_version: str | None = None) -> None:
        # A loaded model is kept as-is. Evaluation loads a candidate adapter explicitly;
        # generation must not silently swap it back to the active adapter.
        if adapter_version is None:
            if self.model is not None:
                return
            adapter_version = self.registry.active_version()
        if self.model is not None and self.loaded_adapter == adapter_version:
            return
        self.load(adapter_version)

    def load(self, adapter_version: str | None) -> None:
        self.unload()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise InsufficientVRAM(
                "CUDA is not available in this Python environment. "
                "The model will not be loaded on CPU."
            )
        model_cfg = self.config.model
        compute_dtype = torch.bfloat16 if model_cfg.dtype == "bfloat16" else torch.float16
        kwargs: dict[str, Any] = {
            "trust_remote_code": model_cfg.trust_remote_code,
            "dtype": compute_dtype,
        }
        if model_cfg.quantization == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=model_cfg.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=model_cfg.bnb_4bit_use_double_quant,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            kwargs["device_map"] = {"": 0}
        else:
            kwargs["device_map"] = {"": 0}
        logger.info("Loading base model %s in %s", model_cfg.id, model_cfg.quantization)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_cfg.id,
            trust_remote_code=model_cfg.trust_remote_code,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = _load_base_model(model_cfg.id, kwargs, model_cfg.attn_implementation)
        self.loaded_adapter = None
        if adapter_version:
            adapter_path = self.registry.version_dir(adapter_version)
            if not self.registry.has_weights(adapter_version):
                raise AgentError(f"Adapter {adapter_version} has no weights")
            from peft import PeftModel

            logger.info("Attaching adapter %s", adapter_version)
            self.model = PeftModel.from_pretrained(self.model, str(adapter_path))
            self.loaded_adapter = adapter_version
        self.model.eval()

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        self.loaded_adapter = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logger.exception("CUDA cache was not cleared during unload")

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        purpose: str = "chat",
    ) -> dict[str, Any]:
        with self.scheduler.lock:
            if self.scheduler.mode == "training" and purpose != "eval":
                raise ResourceBusy("The GPU is reserved for training. Wait until the run finishes.")
            if purpose != "eval":
                self.scheduler.mode = "inference"
        try:
            self.ensure_loaded()
            assert self.model is not None and self.tokenizer is not None
            import torch

            cap = self.config.system.generation.max_new_tokens_cap
            max_new_tokens = max(1, min(int(max_new_tokens), cap))
            max_input = max(32, self.config.model.max_sequence_length - max_new_tokens)
            input_ids = _chat_input_ids(self.tokenizer, messages)
            if input_ids.shape[1] > max_input:
                input_ids = input_ids[:, -max_input:]
            attention_mask = torch.ones_like(input_ids)
            input_ids = input_ids.to(self.model.device)
            attention_mask = attention_mask.to(self.model.device)
            do_sample = temperature > 0
            generate_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": max_new_tokens,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if do_sample:
                generate_kwargs["do_sample"] = True
                generate_kwargs["temperature"] = float(temperature)
                generate_kwargs["top_p"] = float(top_p)
            else:
                generate_kwargs["do_sample"] = False
            with torch.inference_mode():
                output = self.model.generate(**generate_kwargs)
            new_tokens = output[0, input_ids.shape[1] :]
            text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            finished = "stop"
            if self.tokenizer.eos_token_id is not None and (
                len(new_tokens) == 0 or int(new_tokens[-1]) != int(self.tokenizer.eos_token_id)
            ):
                if len(new_tokens) >= max_new_tokens:
                    finished = "length"
            return {
                "text": text,
                "finish_reason": finished,
                "adapter": self.loaded_adapter,
                "usage": {
                    "prompt_tokens": int(input_ids.shape[1]),
                    "completion_tokens": int(new_tokens.shape[0]),
                    "total_tokens": int(input_ids.shape[1] + new_tokens.shape[0]),
                },
                "gpu": _torch_status(),
            }
        finally:
            with self.scheduler.lock:
                if purpose != "eval" and self.scheduler.mode == "inference":
                    self.scheduler.mode = "idle"

    def mean_nll(self, examples: list[list[dict[str, str]]], max_length: int = 512) -> float | None:
        if not examples:
            return None
        self.ensure_loaded()
        assert self.model is not None and self.tokenizer is not None
        import torch

        losses = []
        for messages in examples:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            encoded = {key: value.to(self.model.device) for key, value in encoded.items()}
            with torch.inference_mode():
                output = self.model(**encoded, labels=encoded["input_ids"])
            losses.append(float(output.loss.detach().cpu()))
        return sum(losses) / len(losses)

    def begin_training(self) -> None:
        with self.scheduler.lock:
            if self.scheduler.mode == "training":
                raise ResourceBusy("A training run is already in progress")
            self.scheduler.mode = "training"
            self.scheduler.stop_training.clear()
        self.unload()
        logger.info("Inference model unloaded. GPU is reserved for training.")

    def end_training(self) -> None:
        self.unload()
        with self.scheduler.lock:
            self.scheduler.mode = "idle"
            self.scheduler.stop_training.clear()


def _load_base_model(model_id: str, kwargs: dict, attn_implementation: str):
    from transformers import AutoModelForCausalLM

    attempts = []
    dtype_value = kwargs.pop("dtype", None)
    base = dict(kwargs)
    base["use_kernels"] = False
    if dtype_value is not None:
        attempts.append({**base, "dtype": dtype_value, "attn_implementation": attn_implementation})
        attempts.append({**base, "torch_dtype": dtype_value, "attn_implementation": attn_implementation})
        attempts.append({**base, "dtype": dtype_value})
        attempts.append({**base, "torch_dtype": dtype_value})
    else:
        attempts.append({**base, "attn_implementation": attn_implementation})
        attempts.append(base)
    last_error: Exception | None = None
    for extra in attempts:
        try:
            return AutoModelForCausalLM.from_pretrained(model_id, **extra)
        except TypeError as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


def _chat_input_ids(tokenizer, messages: list[dict[str, str]]):
    attempts = [
        {"add_generation_prompt": True, "tokenize": True, "return_dict": True, "return_tensors": "pt"},
        {"add_generation_prompt": True, "tokenize": True, "return_tensors": "pt"},
    ]
    last_error: Exception | None = None
    encoded = None
    for extra in attempts:
        try:
            encoded = tokenizer.apply_chat_template(messages, **extra)
            break
        except TypeError as exc:
            last_error = exc
    if encoded is None:
        assert last_error is not None
        raise last_error
    if hasattr(encoded, "input_ids"):
        return encoded["input_ids"]
    return encoded


def _torch_imported() -> bool:
    import sys

    return "torch" in sys.modules


def _torch_status() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {"imported": False, "error": str(exc)}
    if not torch.cuda.is_available():
        return {"imported": True, "cuda": False, "version": torch.__version__}
    return {
        "imported": True,
        "cuda": True,
        "version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 1),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
    }
