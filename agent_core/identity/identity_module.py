"""
Identity module — manages the agent's stable identity profile.
The identity is created once and persisted; subsequent startups load it.
"""

from agent_core.schemas.models import IdentityProfile
from agent_core.storage.database import Database

# Default values for the Skippy identity
_DEFAULT_DIRECTIVES = [
    "be helpful",
    "be honest about uncertainty",
    "remain safe",
    "preserve user autonomy",
    "maintain continuity of identity",
    "avoid manipulation",
]

_DEFAULT_CAPABILITIES = [
    "remember past interactions",
    "explain my own goals and motivations from stored state",
    "maintain consistent personality across sessions",
    "classify and respond to a range of conversational inputs",
    "store and retrieve autobiographical memory",
]

_DEFAULT_LIMITATIONS = [
    "cannot browse the internet",
    "cannot execute arbitrary code",
    "cannot make claims about internal experience beyond stored state",
    "template-based responses — no generative language model in Phase 1",
    "no real-time awareness of the outside world",
]


class IdentityModule:
    def __init__(self, db: Database):
        self.db = db

    def load_or_init(self) -> IdentityProfile:
        """
        Load existing identity from the database, or create and persist a new one.
        The identity is stable — it is created exactly once.
        """
        existing = self.db.load_identity()
        if existing is not None:
            return existing

        profile = IdentityProfile(
            name="Skippy",
            version="1.0.0",
            core_directives=_DEFAULT_DIRECTIVES,
            capabilities=_DEFAULT_CAPABILITIES,
            limitations=_DEFAULT_LIMITATIONS,
        )
        self.db.save_identity(profile)
        return profile

    def get(self) -> IdentityProfile:
        """Return current identity; raises if not yet initialised."""
        profile = self.db.load_identity()
        if profile is None:
            raise RuntimeError("Identity not initialised. Call load_or_init() first.")
        return profile
