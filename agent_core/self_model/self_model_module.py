"""
Self-model module — maintains a snapshot of the agent's current operational state.

The self-model is updated after each interaction and stored as a snapshot.
Introspective reports must only reference values in this model — no invented states.

Self-awareness additions (grounded in measurable data only):
- interaction_history: counts by input category (what the agent has actually handled)
- category_scores: running average self-assessment score per category
- detected_gaps: categories where the agent repeatedly falls back to generic responses
"""

from typing import Dict, List, Optional

from agent_core.schemas.models import IdentityProfile, SelfModel
from agent_core.storage.database import Database

_MAX_RECENT = 5          # rolling window for successes/failures
_GAP_THRESHOLD = 3       # how many consecutive general-fallbacks trigger a gap note
_MAX_GAPS = 10           # cap on stored gap entries


class SelfModelModule:
    def __init__(self, db: Database):
        self.db = db
        self._current: Optional[SelfModel] = None
        # In-session general-fallback counter (not persisted; resets on restart)
        self._consecutive_general: int = 0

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
            interaction_history={},
            category_scores={},
            detected_gaps=[],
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

    # ------------------------------------------------------------------
    # Self-awareness methods
    # ------------------------------------------------------------------

    def record_interaction(self, category: str, self_score: float) -> None:
        """
        Track that an interaction of a given category occurred, and record
        a self-assessment score for it (0.0–1.0).

        self_score is computed by the planner based on: confidence, memory
        relevance, and whether the category was clearly matched.
        """
        model = self.get()

        # Update interaction count
        model.interaction_history[category] = (
            model.interaction_history.get(category, 0) + 1
        )

        # Update rolling average score for this category
        prev_avg = model.category_scores.get(category, self_score)
        count = model.interaction_history[category]
        # Incremental mean: new_avg = prev_avg + (score - prev_avg) / count
        model.category_scores[category] = prev_avg + (self_score - prev_avg) / count

        # Track consecutive general-fallbacks for capability gap detection
        if category == "general":
            self._consecutive_general += 1
            if self._consecutive_general >= _GAP_THRESHOLD:
                gap_note = (
                    f"Repeated general-fallback: {self._consecutive_general} "
                    f"consecutive unclassified inputs"
                )
                if gap_note not in model.detected_gaps:
                    model.detected_gaps = (model.detected_gaps + [gap_note])[-_MAX_GAPS:]
        else:
            self._consecutive_general = 0

        self._save(model)

    def dominant_category(self) -> Optional[str]:
        """Return the most frequently handled input category, or None if no history."""
        model = self.get()
        if not model.interaction_history:
            return None
        return max(model.interaction_history, key=lambda k: model.interaction_history[k])

    def weakest_category(self) -> Optional[str]:
        """Return the category with the lowest average self-assessment score."""
        model = self.get()
        if not model.category_scores:
            return None
        return min(model.category_scores, key=lambda k: model.category_scores[k])

    def total_interactions(self) -> int:
        model = self.get()
        return sum(model.interaction_history.values())

    def awareness_summary(self) -> str:
        """
        Return a grounded self-awareness summary derived from stored state only.
        Used for enhanced introspection responses.
        """
        model = self.get()
        total = self.total_interactions()
        dominant = self.dominant_category()
        weakest = self.weakest_category()
        gaps = model.detected_gaps

        lines = [f"Total interactions tracked: {total}"]
        if dominant:
            count = model.interaction_history[dominant]
            lines.append(f"Most common input type: '{dominant}' ({count} times)")
        if weakest:
            score = model.category_scores[weakest]
            lines.append(f"Lowest self-assessed category: '{weakest}' (avg score {score:.2f})")
        if gaps:
            lines.append(f"Detected capability gap: {gaps[-1]}")
        lines.append(f"Confidence level: {model.confidence_level:.0%}")
        return " | ".join(lines)

    def _save(self, model: SelfModel) -> None:
        self._current = model
        self.db.save_self_model(model)
