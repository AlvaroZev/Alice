"""Decide when approved examples become a new adapter, then keep it only if evaluation passes."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from app.adapters import AdapterRegistry
from app.core.config import AppConfig
from app.core.database import Database
from app.core.errors import AgentError
from app.evaluation.engine import (
    dataset_targets_preference,
    decide_acceptance,
    evaluate_suite,
    load_suite,
)
from app.inference import ModelRuntime
from app.training.dataset_builder import mix_replay, split_train_val, write_dataset

logger = logging.getLogger(__name__)


def should_train(pending: int, threshold: int, force: bool) -> bool:
    if pending <= 0:
        return False
    if force:
        return True
    return pending >= threshold


class ContinualLearningController:
    def __init__(
        self,
        config: AppConfig,
        database: Database,
        registry: AdapterRegistry,
        runtime: ModelRuntime,
    ):
        self.config = config
        self.database = database
        self.registry = registry
        self.runtime = runtime

    def status(self) -> dict[str, Any]:
        pending = self.database.count_training_examples("pending")
        threshold = self.config.system.training_example_threshold
        latest = self.database.latest_run()
        return {
            "pending_examples": pending,
            "threshold": threshold,
            "ready": pending >= threshold,
            "auto_train": self.config.system.auto_train,
            "gpu_mode": self.runtime.scheduler.mode,
            "active_adapter": self.registry.active_version(),
            "latest_run": _public_run(latest),
        }

    def request_stop(self) -> dict[str, str]:
        self.runtime.scheduler.stop_training.set()
        return {"status": "stop_requested"}

    def run_cycle(
        self,
        force: bool = False,
        max_steps: int | None = None,
        epochs: int | None = None,
        learning_rate: float | None = None,
        gradient_accumulation_steps: int | None = None,
    ) -> dict[str, Any]:
        pending_count = self.database.count_training_examples("pending")
        if not should_train(pending_count, self.config.system.training_example_threshold, force):
            raise AgentError(
                f"{pending_count} approved examples are waiting. "
                f"Training starts at {self.config.system.training_example_threshold}, or pass force=true."
            )
        from app.training.engine import run_qlora

        suite = load_suite(self.config.root / "data" / "datasets" / "fixtures" / "eval_suite.json")
        parent = self.registry.active_version()
        run_id = self.database.create_run(parent)
        try:
            baseline = self._baseline(suite)
            recent = self.database.list_training_examples("pending")
            historical = [
                row
                for row in self.database.list_training_examples("used")
                if row["quality"] == "approved" and not row["sensitive"]
            ]
            mixed = mix_replay(
                recent,
                historical,
                self.config.training.replay_ratio,
                self.config.training.max_examples,
            )
            train_rows, val_rows = split_train_val(mixed, self.config.training.val_ratio)
            dataset_version = "ds_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            dataset_dir = self.config.datasets_dir / dataset_version
            write_dataset(
                dataset_dir,
                train_rows,
                val_rows,
                {
                    "dataset_version": dataset_version,
                    "train_ids": [row["id"] for row in train_rows],
                    "val_ids": [row["id"] for row in val_rows],
                    "replayed_ids": [row["id"] for row in train_rows if row not in recent],
                },
            )
            created = self.registry.create_version(
                parent_version=parent,
                base_model=self.config.model.id,
                dataset_version=dataset_version,
                training_configuration={
                    "method": self.config.training.method,
                    "learning_rate": learning_rate or self.config.training.learning_rate,
                    "epochs": epochs or self.config.training.epochs,
                    "max_steps": max_steps,
                    "lora": {
                        "rank": self.config.training.lora.rank,
                        "alpha": self.config.training.lora.alpha,
                        "dropout": self.config.training.lora.dropout,
                        "target_modules": self.config.training.lora.target_modules,
                    },
                },
            )
            version = created["version"]
            output_dir = self.registry.version_dir(version)
            parent_dir = None if parent is None else self.registry.version_dir(parent)
            self.runtime.begin_training()
            try:
                train_report = run_qlora(
                    config=self.config,
                    train_messages=[row["messages"] for row in train_rows],
                    val_messages=[row["messages"] for row in val_rows],
                    output_dir=output_dir,
                    parent_dir=parent_dir,
                    max_steps=max_steps,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                    stop_event=self.runtime.scheduler.stop_training,
                )
            finally:
                self.runtime.end_training()

            self.runtime.load(version)
            candidate = evaluate_suite(self.runtime, suite)
            candidate["validation_loss"] = train_report.get("validation_loss")
            self.runtime.unload()
            trained_preference = dataset_targets_preference(train_rows, suite)
            decision = decide_acceptance(
                baseline,
                candidate,
                self.config.system.evaluation,
                trained_preference,
            )
            self.registry.update_metadata(
                version,
                evaluation_metrics={"baseline": baseline, "candidate": candidate, "decision": decision},
                training_report=train_report,
                weight_sha256=train_report.get("weight_sha256"),
                activation_status="candidate" if decision["accepted"] else "rejected",
            )
            if decision["accepted"]:
                self.registry.activate(version, require_weights=True)
                self.database.mark_examples_used(
                    [row["id"] for row in mixed if row.get("training_status") == "pending" and row.get("id")],
                    dataset_version,
                    "used",
                )
            report = {
                "run_id": run_id,
                "dataset_version": dataset_version,
                "parent_adapter": parent,
                "candidate_adapter": version,
                "accepted": decision["accepted"],
                "decision": decision,
                "baseline": _metrics_only(baseline),
                "candidate": _metrics_only(candidate),
                "training": {
                    "global_step": train_report["global_step"],
                    "train_loss": train_report["train_loss"],
                    "validation_loss": train_report["validation_loss"],
                    "lora_weights_changed": train_report["lora_weights_changed"],
                    "lora_weight_max_delta": train_report["lora_weight_max_delta"],
                    "peak_gpu_allocated_mb": train_report["peak_gpu_allocated_mb"],
                    "parameter_audit": train_report["parameter_audit"],
                },
            }
            self.database.finish_run(
                run_id,
                status="accepted" if decision["accepted"] else "rejected",
                candidate_adapter=version,
                dataset_version=dataset_version,
                accepted=decision["accepted"],
                report=report,
            )
            logger.info("Training cycle %s accepted=%s adapter=%s", run_id, decision["accepted"], version)
            return report
        except Exception as exc:
            logger.exception("Training cycle failed")
            try:
                self.runtime.end_training()
            except Exception:
                logger.exception("Training cleanup failed")
            self.database.finish_run(
                run_id,
                status="failed",
                candidate_adapter=None,
                dataset_version=None,
                accepted=False,
                report={"error": str(exc)},
            )
            raise

    def _baseline(self, suite: list[dict]) -> dict:
        if not suite:
            return {"preference_hit_rate": None, "regression_hit_rate": None, "details": []}
        active = self.registry.active_version()
        self.runtime.load(active)
        metrics = evaluate_suite(self.runtime, suite)
        self.runtime.unload()
        return metrics


def _metrics_only(metrics: dict) -> dict:
    return {
        "preference_hit_rate": metrics.get("preference_hit_rate"),
        "regression_hit_rate": metrics.get("regression_hit_rate"),
        "validation_loss": metrics.get("validation_loss"),
    }


def _public_run(run: dict | None) -> dict | None:
    if run is None:
        return None
    return {
        "id": run["id"],
        "status": run["status"],
        "started_at": run["started_at"],
        "finished_at": run["finished_at"],
        "parent_adapter": run["parent_adapter"],
        "candidate_adapter": run["candidate_adapter"],
        "dataset_version": run["dataset_version"],
        "accepted": run["accepted"],
        "report": run.get("report"),
    }
