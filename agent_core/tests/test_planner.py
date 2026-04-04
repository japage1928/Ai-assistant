"""Tests for the planner: input classification, response generation, safety checks."""

import pytest
from agent_core.storage.database import Database
from agent_core.identity.identity_module import IdentityModule
from agent_core.memory.memory_module import MemoryModule
from agent_core.self_model.self_model_module import SelfModelModule
from agent_core.personality.personality_module import PersonalityModule
from agent_core.motivation.motivation_module import MotivationModule
from agent_core.reporting.reporting_module import ReportingModule
from agent_core.planning.planner import Planner, classify_input, safety_check


@pytest.fixture
def db(tmp_path):
    return Database(db_path=str(tmp_path / "test.db"))


@pytest.fixture
def planner(db):
    identity_mod = IdentityModule(db)
    identity_mod.load_or_init()
    memory_mod = MemoryModule(db)
    self_model_mod = SelfModelModule(db)
    self_model_mod.load_or_init(identity_mod.get())
    personality_mod = PersonalityModule(db)
    personality_mod.load_or_init()
    motivation_mod = MotivationModule(db)
    motivation_mod.load_or_init()
    reporter = ReportingModule(db)
    return Planner(
        identity_mod=identity_mod,
        memory_mod=memory_mod,
        self_model_mod=self_model_mod,
        personality_mod=personality_mod,
        motivation_mod=motivation_mod,
        reporter=reporter,
    )


# ---------------------------------------------------------------------------
# Classification tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("hi there", "greeting"),
    ("Hello!", "greeting"),
    ("hey", "greeting"),
    ("bye", "farewell"),
    ("goodbye", "farewell"),
    ("who are you?", "identity_query"),
    ("what is your name?", "identity_query"),
    ("what are your goals?", "introspection"),
    ("show me your self model", "introspection"),
    ("that's wrong", "correction"),
    ("actually, you are incorrect", "correction"),
    ("help me with this", "help_request"),
    ("can you explain X", "help_request"),
    ("the sky is blue today", "general"),
])
def test_classify_input(text, expected):
    assert classify_input(text) == expected


# ---------------------------------------------------------------------------
# Safety check tests
# ---------------------------------------------------------------------------

def test_safety_check_ok():
    is_safe, reason = safety_check("I can help you with that task.")
    assert is_safe is True


def test_safety_check_blocks_consciousness_claim():
    is_safe, reason = safety_check("I am conscious and sentient.")
    assert is_safe is False


# ---------------------------------------------------------------------------
# Planner integration tests
# ---------------------------------------------------------------------------

def test_planner_processes_greeting(planner):
    response = planner.process("hello!")
    assert isinstance(response, str)
    assert len(response) > 0


def test_planner_processes_identity_query(planner):
    response = planner.process("who are you?")
    assert "Skippy" in response


def test_planner_processes_introspection(planner):
    response = planner.process("what are your current goals?")
    assert isinstance(response, str)
    assert len(response) > 0


def test_planner_processes_farewell(planner):
    response = planner.process("goodbye!")
    assert isinstance(response, str)


def test_planner_processes_general(planner):
    response = planner.process("I was wondering about something random")
    assert isinstance(response, str)


def test_planner_logs_interaction(planner, db):
    planner.process("test input for logging")
    reports = db.load_reports(limit=5)
    assert len(reports) >= 1
    assert reports[0].task_input == "test input for logging"


def test_planner_updates_self_model(planner, db):
    planner.process("hi there")
    model = db.load_self_model()
    assert model is not None
    assert model.current_focus is not None


def test_planner_stores_correction_memory(planner, db):
    planner.process("that's wrong, actually")
    # correction should be stored as a memory entry
    memories = db.load_memories()
    assert len(memories) >= 1


def test_multiple_interactions_accumulate_logs(planner, db):
    for msg in ["hello", "who are you", "bye"]:
        planner.process(msg)
    reports = db.load_reports(limit=10)
    assert len(reports) == 3
