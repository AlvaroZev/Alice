"""Versioned LoRA adapters. The base model is never stored or overwritten here."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.errors import AgentError, NotFound


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


class AdapterRegistry:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.versions_dir = self.root / "versions"
        self.active_dir = self.root / "active"
        self.base_dir = self.root / "base"
        for directory in (self.versions_dir, self.active_dir, self.base_dir):
            directory.mkdir(parents=True, exist_ok=True)
        notice = self.base_dir / "README.txt"
        if not notice.exists():
            notice.write_text(
                "The frozen base model is loaded from the Hugging Face cache.\n"
                "This directory is a marker so base weights are never written beside adapters.\n",
                encoding="utf-8",
            )
        self.reconcile()

    def next_version_name(self) -> str:
        numbers = []
        for path in self.versions_dir.iterdir():
            if path.is_dir() and path.name.startswith("adapter_"):
                suffix = path.name.split("_", 1)[1]
                if suffix.isdigit():
                    numbers.append(int(suffix))
        return f"adapter_{(max(numbers) + 1) if numbers else 1:04d}"

    def create_version(
        self,
        parent_version: str | None,
        base_model: str,
        dataset_version: str,
        training_configuration: dict[str, Any],
    ) -> dict[str, Any]:
        name = self.next_version_name()
        path = self.versions_dir / name
        path.mkdir(parents=True, exist_ok=False)
        metadata = {
            "version": name,
            "created_at": _now(),
            "parent_version": parent_version,
            "base_model": base_model,
            "dataset_version": dataset_version,
            "training_configuration": training_configuration,
            "evaluation_metrics": None,
            "activation_status": "building",
            "weight_sha256": None,
        }
        self.write_metadata(name, metadata)
        return metadata

    def version_dir(self, version: str) -> Path:
        path = self.versions_dir / version
        if not path.is_dir():
            raise NotFound(f"Unknown adapter version: {version}")
        return path

    def read_metadata(self, version: str) -> dict[str, Any]:
        path = self.version_dir(version) / "metadata.json"
        if not path.exists():
            raise NotFound(f"Adapter metadata missing: {version}")
        return json.loads(path.read_text(encoding="utf-8"))

    def write_metadata(self, version: str, metadata: dict[str, Any]) -> None:
        _atomic_write(self.version_dir(version) / "metadata.json", json.dumps(metadata, indent=2))

    def update_metadata(self, version: str, **fields: Any) -> dict[str, Any]:
        metadata = self.read_metadata(version)
        metadata.update(fields)
        self.write_metadata(version, metadata)
        return metadata

    def list_versions(self) -> list[dict[str, Any]]:
        versions = []
        for path in sorted(self.versions_dir.iterdir()):
            if (path / "metadata.json").exists():
                versions.append(json.loads((path / "metadata.json").read_text(encoding="utf-8")))
        return versions

    def has_weights(self, version: str) -> bool:
        path = self.version_dir(version)
        return (path / "adapter_model.safetensors").exists() or (path / "adapter_model.bin").exists()

    def active_version(self) -> str | None:
        pointer = self.active_dir / "active.json"
        if not pointer.exists():
            return None
        payload = json.loads(pointer.read_text(encoding="utf-8"))
        version = payload.get("version")
        if not version:
            return None
        if not (self.versions_dir / version).is_dir():
            return None
        return version

    def activate(self, version: str, require_weights: bool = True) -> dict[str, Any]:
        self.version_dir(version)
        if require_weights and not self.has_weights(version):
            raise AgentError(f"Adapter {version} has no saved weights and was not activated")
        current = self.active_version()
        pointer = {"version": version, "activated_at": _now()}
        _atomic_write(self.active_dir / "active.json", json.dumps(pointer, indent=2))
        history = self.active_dir / "history.jsonl"
        with history.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"version": version, "activated_at": pointer["activated_at"]}) + "\n")
        if current and current != version:
            self.update_metadata(current, activation_status="inactive")
        metadata = self.update_metadata(version, activation_status="active", activated_at=pointer["activated_at"])
        return metadata

    def rollback(self) -> dict[str, Any]:
        active = self.active_version()
        if active is None:
            raise AgentError("No active adapter to roll back")
        parent = self.read_metadata(active).get("parent_version")
        if not parent:
            raise AgentError(f"{active} has no parent adapter. Refusing to clear the active model implicitly.")
        return self.activate(parent, require_weights=self.has_weights(parent))

    def reconcile(self) -> None:
        active = self.active_version()
        for metadata in self.list_versions():
            version = metadata["version"]
            status = metadata.get("activation_status")
            if version == active and status != "active":
                self.update_metadata(version, activation_status="active")
            elif version != active and status == "active":
                self.update_metadata(version, activation_status="inactive")
