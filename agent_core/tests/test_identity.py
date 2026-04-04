"""Tests for the identity module."""

import pytest
from agent_core.storage.database import Database
from agent_core.identity.identity_module import IdentityModule, _DEFAULT_DIRECTIVES


@pytest.fixture
def db(tmp_path):
    return Database(db_path=str(tmp_path / "test.db"))


def test_init_creates_default_identity(db):
    mod = IdentityModule(db)
    identity = mod.load_or_init()
    assert identity.name == "Skippy"
    assert identity.version == "1.0.0"
    assert len(identity.core_directives) > 0
    assert "be helpful" in identity.core_directives


def test_init_is_idempotent(db):
    mod = IdentityModule(db)
    first = mod.load_or_init()
    second = mod.load_or_init()
    # same agent_id across calls
    assert first.agent_id == second.agent_id


def test_get_returns_identity(db):
    mod = IdentityModule(db)
    mod.load_or_init()
    identity = mod.get()
    assert identity.name == "Skippy"


def test_get_raises_without_init(db):
    mod = IdentityModule(db)
    with pytest.raises(RuntimeError, match="not initialised"):
        mod.get()


def test_identity_persists_across_instances(tmp_path):
    path = str(tmp_path / "persist.db")
    mod1 = IdentityModule(Database(path))
    first = mod1.load_or_init()

    mod2 = IdentityModule(Database(path))
    second = mod2.load_or_init()
    assert first.agent_id == second.agent_id
    assert first.name == second.name


def test_capabilities_not_empty(db):
    mod = IdentityModule(db)
    identity = mod.load_or_init()
    assert len(identity.capabilities) > 0


def test_limitations_not_empty(db):
    mod = IdentityModule(db)
    identity = mod.load_or_init()
    assert len(identity.limitations) > 0
