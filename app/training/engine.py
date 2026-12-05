"""QLoRA supervised fine-tuning.

The base model is loaded in 4-bit and frozen. Only LoRA weights are optimized and saved.
CPU training is not a fallback: low free VRAM raises InsufficientVRAM.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import logging
import math
import threading
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from app.core.config import AppConfig
from app.core.env import configure_process_env
from app.core.errors import InsufficientVRAM
from app.hardware import query_gpu, recommend_sequence_length

logger = logging.getLogger(__name__)
configure_process_env()


def run_qlora(
    config: AppConfig,
    train_messages: list[list[dict[str, str]]],
    output_dir: Path,
    parent_dir: Path | None = None,
    val_messages: list[list[dict[str, str]]] | None = None,
    max_steps: int | None = None,
    learning_rate: float | None = None,
    epochs: int | None = None,
    max_sequence_length: int | None = None,
    gradient_accumulation_steps: int | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    if not train_messages:
        raise ValueError("Training requires at least one example")
    gpu = query_gpu()
    if gpu is None:
        raise InsufficientVRAM("nvidia-smi returned no GPU. CPU training is disabled.")
    if gpu.vram_free_mb < config.training.min_free_vram_mb:
        raise InsufficientVRAM(
            f"Refusing to train: {gpu.vram_free_mb} MiB free, "
            f"minimum is {config.training.min_free_vram_mb} MiB. "
            "Close GPU applications and retry. Training will not move to the CPU."
        )

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback

    if not torch.cuda.is_available():
        raise InsufficientVRAM(
            "PyTorch cannot see the GPU. Install the CUDA wheel and confirm torch.cuda.is_available(). "
            "CPU training is disabled."
        )
    if not torch.cuda.is_bf16_supported():
        raise InsufficientVRAM("This GPU does not support bf16. The configured QLoRA compute dtype is bfloat16.")

    sequence_length = max_sequence_length or recommend_sequence_length(
        gpu.vram_free_mb,
        config.training.max_sequence_length,
    )
    if sequence_length != config.training.max_sequence_length:
        logger.info(
            "Sequence length reduced from %s to %s because %s MiB is free",
            config.training.max_sequence_length,
            sequence_length,
            gpu.vram_free_mb,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = config.model
    train_cfg = config.training
    tokenizer = AutoTokenizer.from_pretrained(model_cfg.id, trust_remote_code=model_cfg.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=model_cfg.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=model_cfg.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = _load_causal_lm(
        model_cfg.id,
        quantization=quantization,
        dtype=torch.bfloat16,
        trust_remote_code=model_cfg.trust_remote_code,
        attn_implementation=model_cfg.attn_implementation,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=train_cfg.gradient_checkpointing,
    )
    if parent_dir is not None:
        logger.info("Continuing from parent adapter %s", parent_dir)
        model = PeftModel.from_pretrained(model, str(parent_dir), is_trainable=True)
    else:
        lora = LoraConfig(
            r=train_cfg.lora.rank,
            lora_alpha=train_cfg.lora.alpha,
            lora_dropout=train_cfg.lora.dropout,
            bias=train_cfg.lora.bias,
            task_type="CAUSAL_LM",
            target_modules=list(train_cfg.lora.target_modules),
        )
        model = get_peft_model(model, lora)
    for name, param in model.named_parameters():
        wants_grad = "lora_" in name
        try:
            param.requires_grad = wants_grad
        except RuntimeError:
            if wants_grad:
                raise
    model.train()

    audit = _parameter_audit(model)
    if audit["lora_trainable"] <= 0:
        raise RuntimeError("LoRA initialization produced no trainable parameters")
    if audit["non_lora_trainable"] != 0:
        raise RuntimeError(
            f"Base parameters are trainable ({audit['non_lora_trainable']}). The base model must stay frozen."
        )
    before = _snapshot_lora(model)
    if not before:
        raise RuntimeError("Could not snapshot any LoRA weights")

    texts = [_render(tokenizer, messages) for messages in train_messages]
    from datasets import Dataset

    dataset = Dataset.from_dict({"text": texts})
    grad_accum = (
        train_cfg.gradient_accumulation_steps
        if gradient_accumulation_steps is None
        else gradient_accumulation_steps
    )
    batches = math.ceil(len(dataset) / train_cfg.batch_size)
    if batches < grad_accum:
        logger.info(
            "Reducing gradient_accumulation_steps from %s to 1 for a %s-example dataset",
            grad_accum,
            len(dataset),
        )
        grad_accum = 1

    chosen_lr = train_cfg.learning_rate if learning_rate is None else learning_rate
    chosen_epochs = train_cfg.epochs if epochs is None else epochs
    chosen_steps = train_cfg.max_steps if max_steps is None else max_steps
    optimizer_name = train_cfg.optimizer

    class _StopCallback(TrainerCallback):
        def __init__(self, event: threading.Event | None):
            self.event = event
            self.losses: list[float] = []

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                self.losses.append(float(logs["loss"]))

        def on_step_end(self, args, state, control, **kwargs):
            if self.event is not None and self.event.is_set():
                control.should_training_stop = True

    callback = _StopCallback(stop_event)
    trainer, optimizer_name = _build_trainer(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        output_dir=output_dir,
        epochs=chosen_epochs,
        max_steps=chosen_steps,
        batch_size=train_cfg.batch_size,
        grad_accum=grad_accum,
        learning_rate=chosen_lr,
        sequence_length=sequence_length,
        optimizer_name=optimizer_name,
        seed=train_cfg.seed,
        warmup_ratio=train_cfg.warmup_ratio,
        max_grad_norm=train_cfg.max_grad_norm,
        gradient_checkpointing=train_cfg.gradient_checkpointing,
        callback=callback,
    )
    logger.info(
        "Starting QLoRA: examples=%s seq=%s lr=%s epochs=%s max_steps=%s optim=%s",
        len(dataset),
        sequence_length,
        chosen_lr,
        chosen_epochs,
        chosen_steps,
        optimizer_name,
    )
    train_result = trainer.train()
    post_audit = _parameter_audit(model)
    if post_audit["non_lora_trainable"] != 0:
        raise RuntimeError(
            f"Base parameters became trainable during training ({post_audit['non_lora_trainable']})."
        )
    after = _snapshot_lora(model)
    deltas = _deltas(before, after)
    val_loss = _mean_nll(model, tokenizer, val_messages or [], sequence_length)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    weight_path = output_dir / "adapter_model.safetensors"
    if not weight_path.exists():
        weight_path = output_dir / "adapter_model.bin"
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    report = {
        "method": "qlora",
        "base_model": model_cfg.id,
        "parent_adapter": None if parent_dir is None else str(parent_dir),
        "output_dir": str(output_dir),
        "examples": len(train_messages),
        "sequence_length": sequence_length,
        "learning_rate": chosen_lr,
        "epochs": chosen_epochs,
        "max_steps": chosen_steps,
        "gradient_accumulation_steps": grad_accum,
        "optimizer": optimizer_name,
        "global_step": int(trainer.state.global_step),
        "train_loss": float(train_result.training_loss),
        "logged_losses": callback.losses,
        "validation_loss": val_loss,
        "parameter_audit": audit,
        "parameter_audit_after": post_audit,
        "lora_weight_max_delta": deltas["max_delta"],
        "lora_weights_changed": deltas["changed"],
        "peak_gpu_allocated_mb": peak_mb,
        "gpu_before": gpu.__dict__,
        "weight_file": weight_path.name if weight_path.exists() else None,
        "weight_sha256": _sha256(weight_path) if weight_path.exists() else None,
        "stopped_early": bool(stop_event.is_set()) if stop_event is not None else False,
    }
    if report["global_step"] < 1:
        raise RuntimeError(f"Training finished without an optimizer step: {report}")
    if not math.isfinite(report["train_loss"]):
        raise RuntimeError(f"Training loss is not finite: {report['train_loss']}")
    if not report["lora_weights_changed"]:
        raise RuntimeError("LoRA weights did not change during training")
    del trainer
    del model
    _release()
    logger.info(
        "QLoRA finished: step=%s loss=%s peak_mb=%s delta=%s",
        report["global_step"],
        report["train_loss"],
        peak_mb,
        report["lora_weight_max_delta"],
    )
    return report


def verify_adapter_reloads(config: AppConfig, adapter_dir: Path) -> dict[str, Any]:
    """Load the saved adapter onto a fresh frozen base, then free it."""
    import torch
    from peft import PeftModel

    model = _load_causal_lm(
        config.model.id,
        quantization=_quantization(config),
        dtype=torch.bfloat16,
        trust_remote_code=config.model.trust_remote_code,
        attn_implementation=config.model.attn_implementation,
    )
    peft_model = PeftModel.from_pretrained(model, str(adapter_dir))
    audit = _parameter_audit(peft_model)
    names = [name for name, _ in peft_model.named_parameters() if "lora_" in name]
    del peft_model
    del model
    _release()
    if audit["lora_trainable"] + audit["lora_frozen"] <= 0:
        raise RuntimeError("Reloaded adapter does not contain LoRA parameters")
    return {"reloaded": True, "lora_parameter_tensors": len(names), "parameter_audit": audit}


def _quantization(config: AppConfig):
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=config.model.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=config.model.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def _load_causal_lm(model_id, quantization, dtype, trust_remote_code, attn_implementation):
    from transformers import AutoModelForCausalLM

    attempts = [
        {"dtype": dtype, "attn_implementation": attn_implementation},
        {"torch_dtype": dtype, "attn_implementation": attn_implementation},
        {"dtype": dtype},
        {"torch_dtype": dtype},
    ]
    last_error: Exception | None = None
    for extra in attempts:
        try:
            return AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=quantization,
                device_map={"": 0},
                trust_remote_code=trust_remote_code,
                use_kernels=False,
                **extra,
            )
        except TypeError as exc:
            last_error = exc
            continue
    assert last_error is not None
    raise last_error


def _build_trainer(
    model,
    tokenizer,
    dataset,
    output_dir: Path,
    epochs: int,
    max_steps: int | None,
    batch_size: int,
    grad_accum: int,
    learning_rate: float,
    sequence_length: int,
    optimizer_name: str,
    seed: int,
    warmup_ratio: float,
    max_grad_norm: float,
    gradient_checkpointing: bool,
    callback,
):
    from trl import SFTConfig, SFTTrainer

    values = {
        "output_dir": str(output_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": learning_rate,
        "bf16": True,
        "fp16": False,
        "gradient_checkpointing": gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": 1,
        "save_strategy": "no",
        "report_to": "none",
        "optim": optimizer_name,
        "warmup_ratio": warmup_ratio,
        "lr_scheduler_type": "constant",
        "max_grad_norm": max_grad_norm,
        "remove_unused_columns": False,
        "dataset_text_field": "text",
        "packing": False,
        "completion_only_loss": False,
        "assistant_only_loss": False,
        "max_length": sequence_length,
        "max_seq_length": sequence_length,
        "seed": seed,
        "dataloader_num_workers": 0,
        "disable_tqdm": False,
    }
    if max_steps is not None:
        values["max_steps"] = max_steps
    filtered = _accepted(SFTConfig, values)
    try:
        args = SFTConfig(**filtered)
    except TypeError:
        filtered.pop("optim", None)
        args = SFTConfig(**filtered)
        optimizer_name = "adamw_torch"
    trainer_kwargs = {"model": model, "args": args, "train_dataset": dataset, "callbacks": [callback]}
    signature = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in signature:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in signature:
        trainer_kwargs["tokenizer"] = tokenizer
    try:
        trainer = SFTTrainer(**trainer_kwargs)
        return trainer, filtered.get("optim", optimizer_name)
    except Exception as exc:
        if "optim" not in str(exc).lower() and optimizer_name == "adamw_torch":
            raise
        logger.warning("Retrying trainer with adamw_torch after optimizer error: %s", exc)
        filtered["optim"] = "adamw_torch"
        filtered = _accepted(SFTConfig, filtered)
        args = SFTConfig(**filtered)
        trainer_kwargs["args"] = args
        trainer = SFTTrainer(**trainer_kwargs)
        return trainer, "adamw_torch"


def _accepted(cls, values: dict) -> dict:
    allowed = set(inspect.signature(cls).parameters)
    if is_dataclass(cls):
        allowed |= set(cls.__dataclass_fields__)
    allowed.discard("self")
    return {key: value for key, value in values.items() if key in allowed}


def _render(tokenizer, messages: list[dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def _parameter_audit(model) -> dict[str, int]:
    lora_trainable = 0
    non_lora_trainable = 0
    lora_frozen = 0
    frozen = 0
    for name, param in model.named_parameters():
        count = int(param.numel())
        is_lora = "lora_" in name
        if param.requires_grad and is_lora:
            lora_trainable += count
        elif param.requires_grad:
            non_lora_trainable += count
        elif is_lora:
            lora_frozen += count
        else:
            frozen += count
    return {
        "lora_trainable": lora_trainable,
        "non_lora_trainable": non_lora_trainable,
        "lora_frozen": lora_frozen,
        "frozen": frozen,
    }


def _snapshot_lora(model, limit: int = 4) -> dict:
    import torch

    snapshot = {}
    for name, param in model.named_parameters():
        if param.requires_grad and "lora_" in name:
            snapshot[name] = param.detach().float().cpu().clone()
            if len(snapshot) >= limit:
                break
    return snapshot


def _deltas(before: dict, after: dict) -> dict[str, Any]:
    import torch

    max_delta = 0.0
    changed = False
    for name, left in before.items():
        right = after[name]
        delta = float((left - right).abs().max().item())
        max_delta = max(max_delta, delta)
        if not torch.equal(left, right):
            changed = True
    return {"max_delta": max_delta, "changed": changed}


def _mean_nll(model, tokenizer, examples: list[list[dict[str, str]]], max_length: int) -> float | None:
    if not examples:
        return None
    import torch

    was_training = model.training
    model.eval()
    losses = []
    for messages in examples:
        text = _render(tokenizer, messages)
        encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        with torch.no_grad():
            output = model(**encoded, labels=encoded["input_ids"])
        losses.append(float(output.loss.detach().cpu()))
    if was_training:
        model.train()
    return sum(losses) / len(losses)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _release() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
