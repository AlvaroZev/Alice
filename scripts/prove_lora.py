"""Run a real QLoRA update and prove the base stays frozen while LoRA weights change."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.adapters import AdapterRegistry
from app.core.config import load_config
from app.core.logging import configure_logging
from app.training.engine import run_qlora, verify_adapter_reloads

EXAMPLES = [
    [
        {"role": "user", "content": "Reply with the single token PING."},
        {"role": "assistant", "content": "PING"},
    ],
    [
        {"role": "user", "content": "When asked for the ping token, what do you say?"},
        {"role": "assistant", "content": "PING"},
    ],
    [
        {"role": "user", "content": "Give the ping token."},
        {"role": "assistant", "content": "PING"},
    ],
    [
        {"role": "user", "content": "Ping token, please."},
        {"role": "assistant", "content": "PING"},
    ],
]


def main() -> None:
    config = load_config(ROOT)
    configure_logging(config.logs_dir, config.system.log_level)
    registry = AdapterRegistry(config.adapters_dir)
    created = registry.create_version(
        parent_version=registry.active_version(),
        base_model=config.model.id,
        dataset_version="proof_lora",
        training_configuration={"method": "qlora", "max_steps": 2, "note": "optimizer-step proof"},
    )
    output_dir = registry.version_dir(created["version"])
    report = run_qlora(
        config=config,
        train_messages=EXAMPLES,
        output_dir=output_dir,
        parent_dir=None,
        max_steps=2,
        epochs=1,
        learning_rate=1e-4,
        max_sequence_length=256,
        gradient_accumulation_steps=1,
    )
    reloaded = verify_adapter_reloads(config, output_dir)
    report["reload"] = reloaded
    registry.update_metadata(
        created["version"],
        activation_status="candidate",
        training_report=report,
        weight_sha256=report.get("weight_sha256"),
        evaluation_metrics={"note": "optimizer proof only; not an acceptance run"},
    )
    activated = registry.activate(created["version"], require_weights=True)
    destination = config.reports_dir / "training_proof.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("global_step", "train_loss", "lora_weights_changed", "lora_weight_max_delta", "peak_gpu_allocated_mb", "parameter_audit")}, indent=2))
    if report["global_step"] < 1 or not report["lora_weights_changed"]:
        raise SystemExit("LoRA proof failed")
    if not reloaded["reloaded"]:
        raise SystemExit("Adapter did not reload")


if __name__ == "__main__":
    main()
