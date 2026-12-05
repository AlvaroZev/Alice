"""Show that memory rows and the active adapter pointer survive a new process."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
READER = r"""
import json, sqlite3, sys
from pathlib import Path
root = Path(sys.argv[1])
db = sqlite3.connect(root / "data" / "agent.db")
db.row_factory = sqlite3.Row
row = db.execute("SELECT content, category, status FROM memories WHERE content = ?", ("persistence-token-orchid",)).fetchone()
pointer = json.loads((root / "models" / "adapters" / "active" / "active.json").read_text(encoding="utf-8"))
print(json.dumps({"memory": None if row is None else dict(row), "active": pointer["version"]}))
"""


def main() -> None:
    sys.path.insert(0, str(ROOT))
    from app.adapters import AdapterRegistry
    from app.core.config import load_config
    from app.core.database import Database
    from app.memory import MemoryStore
    from app.memory.embeddings import HashingEmbedder

    config = load_config(ROOT)
    database = Database(config.database_path)
    store = MemoryStore(database, HashingEmbedder(), similarity_threshold=0.2, contradiction_threshold=0.99)
    store.add("episodic", "persistence-token-orchid", source="persistence-test")
    database.close()
    registry = AdapterRegistry(config.adapters_dir)
    active = registry.active_version()
    if active is None:
        raise SystemExit("No active adapter to persist. Run the behavioral experiment first.")
    completed = subprocess.run(
        [str(PYTHON), "-c", READER, str(ROOT)],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    print(json.dumps(payload, indent=2))
    if payload["memory"] is None or payload["memory"]["content"] != "persistence-token-orchid":
        raise SystemExit("Memory did not survive a new process")
    if payload["active"] != active:
        raise SystemExit(f"Active adapter changed across processes: {active} -> {payload['active']}")
    (config.reports_dir / "persistence.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
