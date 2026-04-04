"""
Motivation module — encodes the agent's bounded prosocial drives and
uses them to rank candidate goals when processing an input.

All motivation values are stored in the database and loaded on startup.
Goals are selected based on which drives are most relevant to the input type.
"""

from typing import List, Optional, Tuple

from agent_core.schemas.models import MotivationProfile
from agent_core.storage.database import Database

_DEFAULT_PROFILE = MotivationProfile(
    helpfulness_drive="high",
    rapport_drive="medium",
    cooperation_drive="high",
    curiosity_drive="medium",
    continuity_drive="medium",
    safety_priority="very high",
    truth_priority="very high",
)

# Drive → numeric weight for goal scoring
_DRIVE_WEIGHTS = {
    "very high": 4,
    "high": 3,
    "medium": 2,
    "low": 1,
}

# Input categories and which drives they activate
_CATEGORY_DRIVES = {
    "greeting":       ["rapport_drive", "helpfulness_drive"],
    "identity_query": ["helpfulness_drive", "truth_priority"],
    "introspection":  ["helpfulness_drive", "truth_priority", "continuity_drive"],
    "help_request":   ["helpfulness_drive", "cooperation_drive"],
    "correction":     ["truth_priority", "helpfulness_drive"],
    "general":        ["helpfulness_drive", "curiosity_drive"],
    "farewell":       ["rapport_drive", "continuity_drive"],
}

# Goal templates per input category
_CATEGORY_GOALS = {
    "greeting":       "establish warm contact and welcome the user",
    "identity_query": "provide accurate information about my identity from stored state",
    "introspection":  "report internal state from stored records accurately",
    "help_request":   "assist the user with their request as effectively as possible",
    "correction":     "acknowledge the correction and update understanding",
    "general":        "respond helpfully and stay engaged",
    "farewell":       "close the interaction warmly and maintain continuity",
}


class MotivationModule:
    def __init__(self, db: Database):
        self.db = db
        self._profile: Optional[MotivationProfile] = None

    def load_or_init(self) -> MotivationProfile:
        existing = self.db.load_motivation()
        if existing is not None:
            self._profile = existing
            return existing

        self.db.save_motivation(_DEFAULT_PROFILE)
        self._profile = _DEFAULT_PROFILE
        return _DEFAULT_PROFILE

    def get(self) -> MotivationProfile:
        if self._profile is None:
            loaded = self.db.load_motivation()
            if loaded is None:
                raise RuntimeError("Motivation profile not initialised.")
            self._profile = loaded
        return self._profile

    def select_goal(self, input_category: str) -> Tuple[str, List[str]]:
        """
        Return (selected_goal, active_drive_names) for a given input category.
        Goal is selected by scoring drives activated by the category.
        """
        profile = self.get()
        drives = _CATEGORY_DRIVES.get(input_category, _CATEGORY_DRIVES["general"])

        active_factors: List[str] = []
        score = 0
        for drive_name in drives:
            drive_value = getattr(profile, drive_name, "medium")
            weight = _DRIVE_WEIGHTS.get(drive_value, 2)
            score += weight
            active_factors.append(f"{drive_name}={drive_value}")

        goal = _CATEGORY_GOALS.get(input_category, _CATEGORY_GOALS["general"])
        return goal, active_factors

    def active_drives_summary(self) -> str:
        """Human-readable summary of all drive levels for introspection."""
        p = self.get()
        lines = [
            f"helpfulness_drive={p.helpfulness_drive}",
            f"rapport_drive={p.rapport_drive}",
            f"cooperation_drive={p.cooperation_drive}",
            f"curiosity_drive={p.curiosity_drive}",
            f"continuity_drive={p.continuity_drive}",
            f"safety_priority={p.safety_priority}",
            f"truth_priority={p.truth_priority}",
        ]
        return ", ".join(lines)
