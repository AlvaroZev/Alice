"""Train the call-sign preference and accept the adapter only if evaluation improves."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.adapters import AdapterRegistry
from app.core.config import load_config
from app.core.controller import ContinualLearningController
from app.core.database import Database
from app.core.logging import configure_logging
from app.inference import GpuScheduler, ModelRuntime
from app.training.dataset_builder import DatasetBuilder


def main() -> None:
    config = load_config(ROOT)
    configure_logging(config.logs_dir, config.system.log_level)
    database = Database(config.database_path)
    registry = AdapterRegistry(config.adapters_dir)
    runtime = ModelRuntime(config, registry, GpuScheduler())
    controller = ContinualLearningController(config, database, registry, runtime)
    builder = DatasetBuilder(database)
    rows = json.loads((ROOT / "data" / "datasets" / "fixtures" / "callsign_train.json").read_text(encoding="utf-8"))
    inserted = 0
    for row in rows:
        result = builder.add_example(row["messages"], source="controlled_experiment", quality="approved")
        if not result["duplicate"] and result["training_status"] == "pending":
            inserted += 1
    print(f"pending_inserted {inserted} total_pending {database.count_training_examples('pending')}")
    report = controller.run_cycle(
        force=True,
        epochs=2,
        learning_rate=2e-4,
        max_steps=40,
        gradient_accumulation_steps=1,
    )
    destination = config.reports_dir / "behavioral.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"accepted": report["accepted"], "baseline": report["baseline"], "candidate": report["candidate"], "training": report["training"]}, indent=2))
    if not report["accepted"]:
        raise SystemExit("Behavioral adapter was not accepted")


if __name__ == "__main__":
    main()
