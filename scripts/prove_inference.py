"""Generate one local response and record GPU memory. No external inference API."""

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
    runtime = ModelRuntime(config, AdapterRegistry(config.adapters_dir), GpuScheduler())
    runtime.load(None)
    result = runtime.generate(
        [
            {
                "role": "user",
                "content": "In one sentence, explain what a LoRA adapter is. Be technically precise.",
            }
        ],
        max_new_tokens=80,
        temperature=0.0,
        top_p=1.0,
    )
    payload = {
        "model": config.model.id,
        "text": result["text"],
        "usage": result["usage"],
        "gpu": result["gpu"],
        "adapter": result["adapter"],
    }
    destination = config.reports_dir / "inference_smoke.json"
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    runtime.unload()
    print(result["text"])
    print(json.dumps(result["gpu"]))
    if len(result["text"].split()) < 5:
        raise SystemExit("Inference output was too short to count as a coherent response")


if __name__ == "__main__":
    main()
