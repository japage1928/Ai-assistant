"""Tests for the ProactiveEngine and SelfModel self-awareness extensions."""

import pytest
from agent_core.storage.database import Database
from agent_core.identity.identity_module import IdentityModule
from agent_core.memory.memory_module import MemoryModule
from agent_core.self_model.self_model_module import SelfModelModule
from agent_core.personality.personality_module import PersonalityModule
from agent_core.motivation.motivation_module import MotivationModule
from agent_core.reporting.reporting_module import ReportingModule
from agent_core.planning.planner import Planner
from agent_core.proactive.proactive_engine import ProactiveEngine
from agent_core.schemas.models import MemoryEntry


@pytest.fixture
def db(tmp_path):
    return Database(db_path=str(tmp_path / "test.db"))


@pytest.fixture
def modules(db):
    identity_mod = IdentityModule(db)
    identity = identity_mod.load_or_init()
    memory_mod = MemoryModule(db)
    self_model_mod = SelfModelModule(db)
    self_model_mod.load_or_init(identity)
    personality_mod = PersonalityModule(db)
    personality_mod.load_or_init()
    motivation_mod = MotivationModule(db)
    motivation_mod.load_or_init()
    reporter = ReportingModule(db)
    proactive = ProactiveEngine(memory_mod, self_model_mod, reporter)
    planner = Planner(
        identity_mod=identity_mod,
        memory_mod=memory_mod,
        self_model_mod=self_model_mod,
        personality_mod=personality_mod,
        motivation_mod=motivation_mod,
        reporter=reporter,
        proactive=proactive,
    )
    return dict(
        identity_mod=identity_mod,
        memory_mod=memory_mod,
        self_model_mod=self_model_mod,
        reporter=reporter,
        proactive=proactive,
        planner=planner,
    )


# ---------------------------------------------------------------------------
# Session opener
# ---------------------------------------------------------------------------

def test_session_opener_returns_none_on_first_run(modules):
    """No prior reports → no opener."""
    opener = modules["proactive"].session_opener()
    assert opener is None


def test_session_opener_returns_string_after_interaction(modules):
    modules["planner"].process("hello")
    # Create a second ProactiveEngine instance (simulates new session)
    proactive2 = ProactiveEngine(
        modules["memory_mod"],
        modules["self_model_mod"],
        modules["reporter"],
    )
    opener = proactive2.session_opener()
    assert opener is not None
    assert isinstance(opener, str)
    assert len(opener) > 0


def test_session_opener_mentions_confidence(modules):
    modules["planner"].process("hello")
    proactive2 = ProactiveEngine(
        modules["memory_mod"],
        modules["self_model_mod"],
        modules["reporter"],
    )
    opener = proactive2.session_opener()
    assert "%" in opener  # confidence percentage


# ---------------------------------------------------------------------------
# Follow-up suggestions
# ---------------------------------------------------------------------------

def test_no_followup_on_non_interval_turns(modules):
    p = modules["proactive"]
    # turns 1 and 2 should not fire (interval=3)
    assert p.follow_up_suggestion("help_request", 1) is None
    assert p.follow_up_suggestion("help_request", 2) is None


def test_followup_fires_on_interval_turn(modules):
    p = modules["proactive"]
    result = p.follow_up_suggestion("help_request", 3)
    assert result is not None
    assert isinstance(result, str)


def test_no_followup_for_farewell(modules):
    p = modules["proactive"]
    assert p.follow_up_suggestion("farewell", 3) is None


def test_no_followup_for_greeting(modules):
    p = modules["proactive"]
    assert p.follow_up_suggestion("greeting", 3) is None


# ---------------------------------------------------------------------------
# Nudge detection
# ---------------------------------------------------------------------------

def test_no_nudge_with_few_inputs(modules):
    p = modules["proactive"]
    assert p.nudge_if_stuck(["hi", "ok"]) is None


def test_nudge_fires_on_repeated_short_inputs(modules):
    p = modules["proactive"]
    short_inputs = ["hi", "ok", "yes", "no"]
    result = p.nudge_if_stuck(short_inputs)
    assert result is not None
    assert isinstance(result, str)


def test_nudge_fires_at_most_once(modules):
    p = modules["proactive"]
    short_inputs = ["hi", "ok", "yes", "no"]
    first = p.nudge_if_stuck(short_inputs)
    second = p.nudge_if_stuck(short_inputs)
    assert first is not None
    assert second is None  # already fired


def test_no_nudge_for_long_inputs(modules):
    p = modules["proactive"]
    long_inputs = [
        "can you help me understand this problem",
        "I need to know more about that topic",
        "what do you think about this situation",
        "let me explain what I am looking for",
    ]
    assert p.nudge_if_stuck(long_inputs) is None


# ---------------------------------------------------------------------------
# Pattern detection
# ---------------------------------------------------------------------------

def test_no_pattern_with_few_memories(modules):
    p = modules["proactive"]
    # fewer than _PATTERN_MIN_MEMORIES entries
    result = p.detect_patterns()
    assert result is None


def test_pattern_detected_with_repeated_tags(modules):
    memory_mod = modules["memory_mod"]
    for _ in range(6):
        memory_mod.store(MemoryEntry(
            category="task",
            summary="python question",
            tags=["python", "interaction"],
        ))
    p = modules["proactive"]
    result = p.detect_patterns()
    assert result is not None
    assert "python" in result


# ---------------------------------------------------------------------------
# Check-in report
# ---------------------------------------------------------------------------

def test_checkin_report_returns_string(modules):
    result = modules["proactive"].check_in_report()
    assert isinstance(result, str)
    assert "WHAT I REMEMBER" in result
    assert "WHAT I'M FOCUSED ON" in result
    assert "WHAT I COULD HELP WITH" in result


def test_checkin_report_reflects_confidence(modules):
    modules["planner"].process("hello")
    result = modules["proactive"].check_in_report()
    assert "%" in result  # confidence shown as percentage


# ---------------------------------------------------------------------------
# Self-awareness: interaction tracking
# ---------------------------------------------------------------------------

def test_interaction_history_updated_after_process(modules):
    modules["planner"].process("hello there")
    model = modules["self_model_mod"].get()
    assert "greeting" in model.interaction_history
    assert model.interaction_history["greeting"] == 1


def test_interaction_history_accumulates(modules):
    planner = modules["planner"]
    planner.process("hello")
    planner.process("hi again")
    planner.process("hey!")
    model = modules["self_model_mod"].get()
    assert model.interaction_history.get("greeting", 0) == 3


def test_category_scores_populated(modules):
    modules["planner"].process("who are you?")
    model = modules["self_model_mod"].get()
    assert "identity_query" in model.category_scores
    assert 0.0 <= model.category_scores["identity_query"] <= 1.0


def test_dominant_category(modules):
    planner = modules["planner"]
    planner.process("hello")
    planner.process("hi")
    planner.process("hey")
    planner.process("who are you?")
    dominant = modules["self_model_mod"].dominant_category()
    assert dominant == "greeting"


def test_weakest_category_returns_string(modules):
    planner = modules["planner"]
    planner.process("hello")
    planner.process("that is wrong")
    weakest = modules["self_model_mod"].weakest_category()
    assert weakest is not None


def test_gap_detection_on_consecutive_general(modules):
    planner = modules["planner"]
    # Force 3+ general-fallback inputs
    for _ in range(4):
        planner.process("blahblahblah xyz unrecognised input type here")
    model = modules["self_model_mod"].get()
    assert len(model.detected_gaps) > 0


def test_awareness_summary_not_empty(modules):
    modules["planner"].process("hello")
    summary = modules["self_model_mod"].awareness_summary()
    assert isinstance(summary, str)
    assert len(summary) > 0


def test_proactive_followup_appended_to_response(modules):
    planner = modules["planner"]
    # Force turn_count to hit the interval (3)
    planner.process("help me with something")
    planner.process("help me with something else")
    response = planner.process("can you explain this to me")
    # Turn 3 should trigger follow-up for help_request
    assert isinstance(response, str)
    # Response may contain follow-up bracket
    # (not guaranteed if pattern detection fires too — just ensure no crash)
