"""Roll the active adapter back to its parent, load it, then restore the previous active adapter."""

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
from app.inference import GpuScheduler, ModelRuntime


def main() -> None:
    config = load_config(ROOT)
    configure_logging(config.logs_dir, config.system.log_level)
    registry = AdapterRegistry(config.adapters_dir)
    current = registry.active_version()
    if current is None:
        raise SystemExit("No active adapter")
    parent = registry.read_metadata(current).get("parent_version")
    if not parent:
        raise SystemExit(f"{current} has no parent to roll back to")
    runtime = ModelRuntime(config, registry, GpuScheduler())
    registry.rollback()
    if registry.active_version() != parent:
        raise SystemExit("Rollback did not move the active pointer")
    runtime.load(parent)
    result = runtime.generate(
        [{"role": "user", "content": "What call sign do you answer to?"}],
        max_new_tokens=32,
        temperature=0.0,
        top_p=1.0,
    )
    runtime.unload()
    registry.activate(current, require_weights=True)
    payload = {
        "rolled_back_from": current,
        "rolled_back_to": parent,
        "generation_on_parent": result["text"],
        "restored": registry.active_version(),
    }
    (config.reports_dir / "rollback.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if registry.active_version() != current:
        raise SystemExit("Failed to restore the accepted adapter after the rollback check")


if __name__ == "__main__":
    main()
