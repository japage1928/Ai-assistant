"""
Self-model module — maintains a snapshot of the agent's current operational state.

The self-model is updated after each interaction and stored as a snapshot.
Introspective reports must only reference values in this model — no invented states.
"""

from typing import List, Optional

from agent_core.schemas.models import IdentityProfile, SelfModel
from agent_core.storage.database import Database

_MAX_RECENT = 5  # how many successes/failures to retain in the rolling window


class SelfModelModule:
    def __init__(self, db: Database):
        self.db = db
        self._current: Optional[SelfModel] = None

    def load_or_init(self, identity: IdentityProfile) -> SelfModel:
        """
        Load the most recent self-model snapshot, or build a fresh one
        seeded from the identity profile's capability/limitation lists.
        """
        existing = self.db.load_self_model()
        if existing is not None:
            self._current = existing
            return existing

        model = SelfModel(
            active_goals=["respond helpfully to user input"],
            active_commitments=identity.core_directives[:],
            known_capabilities=identity.capabilities[:],
            known_limitations=identity.limitations[:],
            recent_successes=[],
            recent_failures=[],
            confidence_level=0.7,
            current_focus=None,
            notes="Initialised from identity profile.",
        )
        self.db.save_self_model(model)
        self._current = model
        return model

    def get(self) -> SelfModel:
        if self._current is None:
            loaded = self.db.load_self_model()
            if loaded is None:
                raise RuntimeError("Self-model not initialised.")
            self._current = loaded
        return self._current

    def record_success(self, description: str) -> None:
        """Append a success note and persist a new snapshot."""
        model = self.get()
        model.recent_successes = (model.recent_successes + [description])[-_MAX_RECENT:]
        # Small confidence bump, capped at 0.95
        model.confidence_level = min(0.95, model.confidence_level + 0.02)
        self._save(model)

    def record_failure(self, description: str) -> None:
        """Append a failure note and persist a new snapshot."""
        model = self.get()
        model.recent_failures = (model.recent_failures + [description])[-_MAX_RECENT:]
        model.confidence_level = max(0.3, model.confidence_level - 0.03)
        self._save(model)

    def set_focus(self, focus: Optional[str]) -> None:
        model = self.get()
        model.current_focus = focus
        self._save(model)

    def update_goals(self, goals: List[str]) -> None:
        model = self.get()
        model.active_goals = goals
        self._save(model)

    def _save(self, model: SelfModel) -> None:
        self._current = model
        self.db.save_self_model(model)
