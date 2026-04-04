"""Tests for the SQLite storage layer."""

import pytest
from agent_core.storage.database import Database
from agent_core.schemas.models import (
    IdentityProfile,
    MemoryEntry,
    SelfModel,
    PersonalityProfile,
    MotivationProfile,
    InteractionReport,
)


@pytest.fixture
def db(tmp_path):
    return Database(db_path=str(tmp_path / "test.db"))


def test_identity_roundtrip(db):
    profile = IdentityProfile(
        name="TestBot",
        core_directives=["be helpful"],
        capabilities=["remember things"],
        limitations=["no feelings"],
    )
    db.save_identity(profile)
    loaded = db.load_identity()
    assert loaded is not None
    assert loaded.name == "TestBot"
    assert loaded.agent_id == profile.agent_id
    assert "be helpful" in loaded.core_directives


def test_identity_load_empty(db):
    assert db.load_identity() is None


def test_memory_roundtrip(db):
    entry = MemoryEntry(
        category="task",
        summary="Helped user with X",
        tags=["task", "help"],
        importance=0.8,
    )
    db.save_memory(entry)
    memories = db.load_memories()
    assert len(memories) == 1
    assert memories[0].summary == "Helped user with X"
    assert "task" in memories[0].tags


def test_memory_count(db):
    for i in range(3):
        db.save_memory(MemoryEntry(category="task", summary=f"entry {i}"))
    assert db.count_memories() == 3


def test_memory_filter_by_category(db):
    db.save_memory(MemoryEntry(category="task", summary="task entry"))
    db.save_memory(MemoryEntry(category="social", summary="social entry"))
    tasks = db.load_memories(category="task")
    assert len(tasks) == 1
    assert tasks[0].category == "task"


def test_self_model_roundtrip(db):
    model = SelfModel(
        active_goals=["help user"],
        confidence_level=0.8,
        notes="test snapshot",
    )
    db.save_self_model(model)
    loaded = db.load_self_model()
    assert loaded is not None
    assert loaded.active_goals == ["help user"]
    assert abs(loaded.confidence_level - 0.8) < 0.001
    assert loaded.notes == "test snapshot"


def test_self_model_latest_wins(db):
    db.save_self_model(SelfModel(notes="first"))
    db.save_self_model(SelfModel(notes="second"))
    loaded = db.load_self_model()
    assert loaded.notes == "second"


def test_personality_roundtrip(db):
    p = PersonalityProfile(
        label="skippy",
        tone_traits=["warm", "upbeat"],
        warmth_level="high",
    )
    db.save_personality(p)
    loaded = db.load_personality()
    assert loaded is not None
    assert loaded.label == "skippy"
    assert "warm" in loaded.tone_traits


def test_motivation_roundtrip(db):
    m = MotivationProfile(helpfulness_drive="very high")
    db.save_motivation(m)
    loaded = db.load_motivation()
    assert loaded is not None
    assert loaded.helpfulness_drive == "very high"


def test_interaction_log_roundtrip(db):
    report = InteractionReport(
        task_input="hello",
        selected_goal="greet user",
        reasoning_summary="greeting detected",
        response_style_notes="warm, upbeat",
        final_output="Hey there!",
        confidence=0.9,
        motivation_factors=["rapport_drive=medium"],
    )
    db.save_report(report)
    reports = db.load_reports()
    assert len(reports) == 1
    assert reports[0].task_input == "hello"
    assert reports[0].selected_goal == "greet user"


def test_reset_clears_all(db):
    db.save_memory(MemoryEntry(category="task", summary="test"))
    db.reset_all()
    assert db.count_memories() == 0
    assert db.load_identity() is None
