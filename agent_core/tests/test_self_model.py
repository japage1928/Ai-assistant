"""Tests for the self-model module."""

import pytest
from agent_core.storage.database import Database
from agent_core.identity.identity_module import IdentityModule
from agent_core.self_model.self_model_module import SelfModelModule


@pytest.fixture
def db(tmp_path):
    return Database(db_path=str(tmp_path / "test.db"))


@pytest.fixture
def identity(db):
    mod = IdentityModule(db)
    return mod.load_or_init()


@pytest.fixture
def self_model(db, identity):
    mod = SelfModelModule(db)
    mod.load_or_init(identity)
    return mod


def test_init_creates_model(self_model):
    model = self_model.get()
    assert model is not None
    assert len(model.active_goals) > 0
    assert model.confidence_level > 0.0


def test_record_success_bumps_confidence(self_model):
    initial = self_model.get().confidence_level
    self_model.record_success("did something well")
    updated = self_model.get().confidence_level
    assert updated >= initial


def test_record_failure_lowers_confidence(self_model):
    initial = self_model.get().confidence_level
    self_model.record_failure("failed at something")
    updated = self_model.get().confidence_level
    assert updated <= initial


def test_success_entries_capped(self_model):
    for i in range(10):
        self_model.record_success(f"success {i}")
    model = self_model.get()
    assert len(model.recent_successes) <= 5


def test_failure_entries_capped(self_model):
    for i in range(10):
        self_model.record_failure(f"failure {i}")
    model = self_model.get()
    assert len(model.recent_failures) <= 5


def test_set_focus(self_model):
    self_model.set_focus("help request")
    assert self_model.get().current_focus == "help request"


def test_update_goals(self_model):
    self_model.update_goals(["new goal A", "new goal B"])
    assert self_model.get().active_goals == ["new goal A", "new goal B"]


def test_confidence_bounded_above(self_model):
    for _ in range(100):
        self_model.record_success("win")
    assert self_model.get().confidence_level <= 0.95


def test_confidence_bounded_below(self_model):
    for _ in range(100):
        self_model.record_failure("loss")
    assert self_model.get().confidence_level >= 0.3
