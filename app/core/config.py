"""Load YAML configuration into typed objects."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ModelConfig:
    id: str
    trust_remote_code: bool = False
    quantization: str = "4bit"
    dtype: str = "bfloat16"
    device_map: str = "cuda:0"
    max_sequence_length: int = 1024
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    attn_implementation: str = "sdpa"


@dataclass
class LoraConfig:
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    bias: str = "none"
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class TrainingConfig:
    method: str = "qlora"
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    epochs: int = 1
    max_steps: int | None = None
    seed: int = 42
    lora: LoraConfig = field(default_factory=LoraConfig)
    gradient_checkpointing: bool = True
    max_sequence_length: int = 512
    optimizer: str = "paged_adamw_8bit"
    warmup_ratio: float = 0.03
    max_grad_norm: float = 0.3
    min_free_vram_mb: int = 4500
    replay_ratio: float = 0.5
    val_ratio: float = 0.2
    max_examples: int = 256


@dataclass
class GenerationConfig:
    max_new_tokens: int = 256
    max_new_tokens_cap: int = 512
    temperature: float = 0.7
    top_p: float = 0.9


@dataclass
class MemoryConfig:
    top_k: int = 4
    similarity_threshold: float = 0.35
    contradiction_threshold: float = 0.92


@dataclass
class EmbedderConfig:
    backend: str = "transformer"
    model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str = "cpu"


@dataclass
class EvaluationConfig:
    min_preference_gain: float = 0.0
    max_regression_drop: float = 0.34
    require_preference_improvement_when_present: bool = True


@dataclass
class SystemConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    log_level: str = "INFO"
    training_example_threshold: int = 20
    auto_train: bool = False
    allow_cpu_training: bool = False
    confirm_header: str = "X-Local-Confirm"
    confirm_value: str = "yes"
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


@dataclass
class AppConfig:
    root: Path
    model: ModelConfig
    training: TrainingConfig
    system: SystemConfig

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "agent.db"

    @property
    def adapters_dir(self) -> Path:
        return self.root / "models" / "adapters"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets" / "runs"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    def relocated(self, root: Path) -> AppConfig:
        """Point storage at another directory. Model and training hyperparameters stay."""
        return AppConfig(root=root, model=self.model, training=self.training, system=self.system)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing configuration file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file must be a mapping: {path}")
    return data


def _build(cls: type, payload: dict[str, Any]):
    fields = {name: payload[name] for name in getattr(cls, "__dataclass_fields__", {}) if name in payload}
    return cls(**fields)


def load_config(root: Path | None = None) -> AppConfig:
    project = Path(root) if root is not None else Path(os.environ.get("LCLA_ROOT", PROJECT_ROOT))
    model_raw = _load_yaml(project / "config" / "model.yaml").get("model", {})
    training_raw = _load_yaml(project / "config" / "training.yaml").get("training", {})
    system_raw = _load_yaml(project / "config" / "system.yaml").get("system", {})

    lora_raw = training_raw.pop("lora", {}) if isinstance(training_raw, dict) else {}
    generation_raw = system_raw.pop("generation", {}) if isinstance(system_raw, dict) else {}
    memory_raw = system_raw.pop("memory", {}) if isinstance(system_raw, dict) else {}
    embedder_raw = system_raw.pop("embedder", {}) if isinstance(system_raw, dict) else {}
    evaluation_raw = system_raw.pop("evaluation", {}) if isinstance(system_raw, dict) else {}

    training = _build(TrainingConfig, training_raw)
    training.lora = _build(LoraConfig, lora_raw)
    system = _build(SystemConfig, system_raw)
    system.generation = _build(GenerationConfig, generation_raw)
    system.memory = _build(MemoryConfig, memory_raw)
    system.embedder = _build(EmbedderConfig, embedder_raw)
    system.evaluation = _build(EvaluationConfig, evaluation_raw)

    if os.environ.get("LCLA_HOST"):
        system.host = os.environ["LCLA_HOST"]
    if os.environ.get("LCLA_PORT"):
        system.port = int(os.environ["LCLA_PORT"])

    return AppConfig(
        root=project,
        model=_build(ModelConfig, model_raw),
        training=training,
        system=system,
    )
