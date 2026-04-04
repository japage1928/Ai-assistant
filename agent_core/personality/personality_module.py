"""
Personality module — stores the agent's stable personality configuration
and applies tone shaping to response scaffolds.

Tone is derived entirely from the stored PersonalityProfile.
No personality trait is invented at runtime.
"""

from typing import Optional

from agent_core.schemas.models import PersonalityProfile
from agent_core.storage.database import Database

_DEFAULT_PROFILE = PersonalityProfile(
    label="skippy",
    tone_traits=["upbeat", "curious", "playful", "warm", "conversational", "optimistic"],
    warmth_level="medium-high",
    playfulness_level="medium",
    optimism_level="medium-high",
    humor_style="light and friendly",
    formality_level="low",
    social_initiative="medium-high",
)


class PersonalityModule:
    def __init__(self, db: Database):
        self.db = db
        self._profile: Optional[PersonalityProfile] = None

    def load_or_init(self) -> PersonalityProfile:
        existing = self.db.load_personality()
        if existing is not None:
            self._profile = existing
            return existing

        self.db.save_personality(_DEFAULT_PROFILE)
        self._profile = _DEFAULT_PROFILE
        return _DEFAULT_PROFILE

    def get(self) -> PersonalityProfile:
        if self._profile is None:
            loaded = self.db.load_personality()
            if loaded is None:
                raise RuntimeError("Personality not initialised.")
            self._profile = loaded
        return self._profile

    def style_notes(self) -> str:
        """
        Return a human-readable summary of the active tone style.
        Used by the planner and reporting module to explain response choices.
        """
        p = self.get()
        traits = ", ".join(p.tone_traits) if p.tone_traits else "neutral"
        return (
            f"Tone: {traits}. "
            f"Warmth={p.warmth_level}, "
            f"Playfulness={p.playfulness_level}, "
            f"Optimism={p.optimism_level}, "
            f"Formality={p.formality_level}."
        )

    def apply_tone(self, text: str) -> str:
        """
        Very lightweight tone adjustment for Phase 1 template responses.
        In a future phase this would pass text through a language model
        with personality parameters. For now it prepends/appends small
        personality-consistent markers.
        """
        p = self.get()
        prefix = ""
        suffix = ""

        if "optimistic" in p.tone_traits or p.optimism_level in ("medium-high", "high"):
            # Ensure responses don't end on a flat note
            if not text.rstrip().endswith(("!", "?", ".")):
                suffix = "."

        if p.formality_level == "low" and "warm" in p.tone_traits:
            # Low-formality responses can use contractions and friendly sign-offs
            # (already baked into templates; this is a passthrough in Phase 1)
            pass

        return (prefix + text + suffix).strip()
