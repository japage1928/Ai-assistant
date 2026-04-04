"""Tests for the memory module."""

import pytest
from agent_core.storage.database import Database
from agent_core.memory.memory_module import MemoryModule, CATEGORY_CORRECTION, CATEGORY_TASK
from agent_core.schemas.models import MemoryEntry


@pytest.fixture
def db(tmp_path):
    return Database(db_path=str(tmp_path / "test.db"))


@pytest.fixture
def memory(db):
    return MemoryModule(db)


def test_store_and_recall(memory):
    entry = MemoryEntry(
        category=CATEGORY_TASK,
        summary="Completed a task",
        importance=0.9,
    )
    memory.store(entry)
    recent = memory.recall_recent(limit=5)
    assert len(recent) == 1
    assert recent[0].summary == "Completed a task"


def test_store_if_meaningful_correction(memory):
    result = memory.store_if_meaningful(
        category=CATEGORY_CORRECTION,
        summary="User corrected me about X",
        importance=0.5,
    )
    assert result is not None
    assert memory.total_count() == 1


def test_store_if_meaningful_low_importance_task_not_stored(memory):
    result = memory.store_if_meaningful(
        category=CATEGORY_TASK,
        summary="Routine reply",
        importance=0.3,
    )
    assert result is None
    assert memory.total_count() == 0


def test_store_if_meaningful_high_importance_always_stored(memory):
    result = memory.store_if_meaningful(
        category=CATEGORY_TASK,
        summary="Very important task",
        importance=0.9,
    )
    assert result is not None


def test_recall_by_category(memory):
    memory.store(MemoryEntry(category="social", summary="social event"))
    memory.store(MemoryEntry(category="task", summary="task event"))
    social = memory.recall_by_category("social")
    assert len(social) == 1
    assert social[0].category == "social"


def test_find_relevant_keyword_match(memory):
    memory.store(MemoryEntry(
        category="task",
        summary="User asked about Python programming",
        tags=["python", "code"],
    ))
    memory.store(MemoryEntry(
        category="task",
        summary="User asked about cooking recipes",
        tags=["food"],
    ))
    results = memory.find_relevant(["python"])
    assert len(results) >= 1
    assert "python" in results[0].summary.lower() or "python" in results[0].tags


def test_total_count(memory):
    assert memory.total_count() == 0
    for i in range(5):
        memory.store(MemoryEntry(category="task", summary=f"entry {i}"))
    assert memory.total_count() == 5
