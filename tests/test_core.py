from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.adapters import AdapterRegistry
from app.api.server import create_app
from app.core.config import PROJECT_ROOT, load_config
from app.core.controller import should_train
from app.core.database import Database
from app.conversations import ConversationManager
from app.evaluation.engine import decide_acceptance
from app.hardware import probe, recommend_sequence_length
from app.memory import MemoryStore
from app.memory.embeddings import HashingEmbedder
from app.training.dataset_builder import (
    DatasetBuilder,
    contains_secret,
    mix_replay,
    split_train_val,
)

ROOT = PROJECT_ROOT


@pytest.fixture
def config(tmp_path: Path):
    cfg = load_config(ROOT).relocated(tmp_path)
    cfg.system.embedder.backend = "hashing"
    return cfg


def test_hardware_detects_gpu():
    profile = probe("C:\\")
    assert profile.gpu is not None
    assert "4060" in profile.gpu.name
    assert profile.gpu.vram_total_mb >= 8000
    assert profile.ram_mb >= 12000
    assert profile.disk_free_gb > 20


def test_sequence_length_never_exceeds_config():
    assert recommend_sequence_length(8000, 512) == 512
    assert recommend_sequence_length(6000, 1024) == 512
    assert recommend_sequence_length(4000, 1024) == 384


def test_secret_filter_and_dedup(config):
    database = Database(config.database_path)
    builder = DatasetBuilder(database)
    assert contains_secret("api_key = sk-1234567890abcdef")
    messages = [
        {"role": "user", "content": "Remember this password: hunter2"},
        {"role": "assistant", "content": "password = hunter2"},
    ]
    blocked = builder.add_example(messages, source="unit", quality="approved")
    assert blocked["sensitive"] is True
    assert blocked["training_status"] == "excluded"
    clean = [
        {"role": "user", "content": "Say the code word."},
        {"role": "assistant", "content": "The code word is lantern."},
    ]
    first = builder.add_example(clean, source="unit", quality="approved")
    second = builder.add_example(clean, source="unit", quality="approved")
    assert first["duplicate"] is False
    assert second["duplicate"] is True
    assert database.count_training_examples("pending") == 1


def test_replay_and_split_are_deterministic():
    recent = [{"id": f"r{i}", "messages": [{"role": "user", "content": str(i)}]} for i in range(4)]
    historical = [{"id": f"h{i}", "messages": [{"role": "user", "content": f"h{i}"}]} for i in range(6)]
    mixed = mix_replay(recent, historical, replay_ratio=0.5, max_examples=20)
    assert mixed[:4] == recent
    assert len(mixed) > 4
    assert mix_replay(recent, historical, 0.5, 20) == mixed
    train, validation = split_train_val(mixed, 0.25)
    assert train
    assert validation
    assert len(train) + len(validation) == len(mixed)


def test_memory_categories_and_contradiction(config):
    database = Database(config.database_path)
    store = MemoryStore(database, HashingEmbedder(), similarity_threshold=0.2, contradiction_threshold=0.55)
    episodic = store.add("episodic", "The user asked for a hardware audit on Tuesday.", source="test")
    procedural = store.add("procedural", "Always answer with concise technical explanations.", source="test")
    assert episodic["status"] == "active"
    assert procedural["status"] == "active"
    first = store.add("semantic", "the preferred chart color is blue", source="test")
    second = store.add("semantic", "the preferred chart color is green", source="test")
    assert first["status"] == "active"
    assert second["status"] == "pending_clarification"
    assert second["clarification"]["conflicts_with"] == first["id"]
    hits = store.search("what chart color is preferred")
    assert all(hit.id != second["id"] for hit in hits)
    assert any(hit.id == first["id"] for hit in hits)
    store.delete(first["id"])
    assert store.list(status="deleted")[0]["id"] == first["id"]


def test_feedback_creates_training_pair_without_memory_prompt(config):
    database = Database(config.database_path)
    store = MemoryStore(database, HashingEmbedder(), similarity_threshold=0.99, contradiction_threshold=0.99)
    manager = ConversationManager(database, store, DatasetBuilder(database))
    conversation = manager.ensure_conversation(None)
    remembered = manager.record_user_message(conversation, "Remember that the garage code is 1928")
    assert remembered["memory"]["category"] == "semantic"
    manager.record_user_message(conversation, "What is the project code name?")
    assistant_id = manager.record_assistant_message(conversation, "I do not know yet.")
    result = manager.add_feedback(
        conversation_id=conversation,
        message_id=assistant_id,
        kind="correction",
        replacement="The project code name is ATLAS-7.",
    )
    assert result["training_example"]["training_status"] == "pending"
    pending = database.list_training_examples("pending")
    assert pending[0]["messages"][0]["content"] == "What is the project code name?"
    assert "Retrieved memories" not in pending[0]["messages"][0]["content"]
    assert pending[0]["messages"][1]["content"] == "The project code name is ATLAS-7."


def test_negative_feedback_is_not_a_training_target(config):
    database = Database(config.database_path)
    store = MemoryStore(database, HashingEmbedder())
    manager = ConversationManager(database, store, DatasetBuilder(database))
    conversation = manager.ensure_conversation(None)
    manager.record_user_message(conversation, "Explain entropy.")
    assistant_id = manager.record_assistant_message(conversation, "Entropy is a kind of weather.")
    result = manager.add_feedback(conversation, assistant_id, kind="negative", approve_for_training=False)
    assert result["training_example"]["training_status"] == "excluded"
    assert database.count_training_examples("pending") == 0


def test_adapter_activation_is_atomic_and_rollback_uses_parent(tmp_path: Path):
    registry = AdapterRegistry(tmp_path / "adapters")
    first = registry.create_version(None, "Qwen/Qwen2.5-3B-Instruct", "ds1", {"method": "qlora"})
    second = registry.create_version(first["version"], "Qwen/Qwen2.5-3B-Instruct", "ds2", {"method": "qlora"})
    for version in (first["version"], second["version"]):
        (registry.version_dir(version) / "adapter_model.safetensors").write_bytes(b"weights-" + version.encode())
    registry.activate(first["version"])
    registry.activate(second["version"])
    assert registry.active_version() == second["version"]
    rolled = registry.rollback()
    assert rolled["version"] == first["version"]
    assert registry.active_version() == first["version"]
    pointer = (tmp_path / "adapters" / "active" / "active.json").read_text(encoding="utf-8")
    assert first["version"] in pointer
    base_readme = (tmp_path / "adapters" / "base" / "README.txt").read_text(encoding="utf-8")
    assert "never written" in base_readme


def test_training_threshold_blocks_early_cycles():
    assert should_train(0, 20, force=True) is False
    assert should_train(3, 20, force=False) is False
    assert should_train(20, 20, force=False) is True
    assert should_train(1, 20, force=True) is True


def test_acceptance_rejects_regression_and_flat_preference():
    from app.core.config import EvaluationConfig

    config = EvaluationConfig()
    rejected = decide_acceptance(
        {"preference_hit_rate": 0.0, "regression_hit_rate": 1.0},
        {"preference_hit_rate": 0.0, "regression_hit_rate": 1.0},
        config,
        trained_preference=True,
    )
    assert rejected["accepted"] is False
    dropped = decide_acceptance(
        {"preference_hit_rate": 0.0, "regression_hit_rate": 1.0},
        {"preference_hit_rate": 1.0, "regression_hit_rate": 0.4},
        config,
        trained_preference=True,
    )
    assert dropped["accepted"] is False
    accepted = decide_acceptance(
        {"preference_hit_rate": 0.0, "regression_hit_rate": 1.0},
        {"preference_hit_rate": 0.8, "regression_hit_rate": 0.83},
        config,
        trained_preference=True,
    )
    assert accepted["accepted"] is True


def test_api_health_memory_and_protected_training(config):
    with TestClient(create_app(config)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        hardware = client.get("/system/hardware")
        assert hardware.status_code == 200
        assert "4060" in hardware.json()["gpu"]["name"]
        created = client.post("/memory", json={"category": "semantic", "content": "The desk lamp is on the left."})
        assert created.status_code == 200
        memory_id = created.json()["id"]
        listed = client.get("/memory", params={"status": "active"})
        assert any(item["id"] == memory_id for item in listed.json()["memories"])
        denied = client.delete(f"/memory/{memory_id}")
        assert denied.status_code == 428
        removed = client.delete(f"/memory/{memory_id}", headers={"X-Local-Confirm": "yes"})
        assert removed.status_code == 200
        start = client.post("/training/start", json={"force": True})
        assert start.status_code == 428
        blocked = client.post("/training/start", json={"force": True}, headers={"X-Local-Confirm": "yes"})
        assert blocked.status_code == 400
        assert client.get("/adapters/active").json()["version"] is None
        assert client.get("/training/status").json()["pending_examples"] == 0
