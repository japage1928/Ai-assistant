"""
Pydantic data models for the Phase 1 agent framework.
All introspective state is stored and retrieved from these structures.
"""

from datetime import datetime
from typing import Dict, List, Optional
from pydantic import BaseModel, Field
import uuid


def _new_id() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.utcnow()


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------

class IdentityProfile(BaseModel):
    agent_id: str = Field(default_factory=_new_id)
    name: str
    created_at: datetime = Field(default_factory=_now)
    version: str = "1.0.0"
    core_directives: List[str] = Field(default_factory=list)
    capabilities: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

class MemoryEntry(BaseModel):
    memory_id: str = Field(default_factory=_new_id)
    timestamp: datetime = Field(default_factory=_now)
    category: str  # e.g. "task", "preference", "correction", "social"
    summary: str
    details: str = ""
    tags: List[str] = Field(default_factory=list)
    importance: float = 0.5  # 0.0 – 1.0
    related_task: Optional[str] = None
    outcome: Optional[str] = None
    self_assessment: Optional[str] = None


# ---------------------------------------------------------------------------
# Self-Model
# ---------------------------------------------------------------------------

class SelfModel(BaseModel):
    active_goals: List[str] = Field(default_factory=list)
    active_commitments: List[str] = Field(default_factory=list)
    known_capabilities: List[str] = Field(default_factory=list)
    known_limitations: List[str] = Field(default_factory=list)
    recent_successes: List[str] = Field(default_factory=list)
    recent_failures: List[str] = Field(default_factory=list)
    confidence_level: float = 0.7  # 0.0 – 1.0
    current_focus: Optional[str] = None
    notes: str = ""
    # Self-awareness: tracks how many interactions of each category have occurred
    interaction_history: Dict[str, int] = Field(default_factory=dict)
    # Self-awareness: cumulative self-assessment scores (0.0–1.0) per category
    category_scores: Dict[str, float] = Field(default_factory=dict)
    # Capability gaps detected from repeated general-fallback interactions
    detected_gaps: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Personality
# ---------------------------------------------------------------------------

class PersonalityProfile(BaseModel):
    label: str = "skippy"
    tone_traits: List[str] = Field(default_factory=list)
    warmth_level: str = "medium-high"      # low / medium / medium-high / high
    playfulness_level: str = "medium"
    optimism_level: str = "medium-high"
    humor_style: str = "light and friendly"
    formality_level: str = "low"           # low / medium / high
    social_initiative: str = "medium-high"


# ---------------------------------------------------------------------------
# Motivation
# ---------------------------------------------------------------------------

class MotivationProfile(BaseModel):
    helpfulness_drive: str = "high"        # low / medium / high / very high
    rapport_drive: str = "medium"
    cooperation_drive: str = "high"
    curiosity_drive: str = "medium"
    continuity_drive: str = "medium"
    safety_priority: str = "very high"
    truth_priority: str = "very high"


# ---------------------------------------------------------------------------
# Interaction Report
# ---------------------------------------------------------------------------

class InteractionReport(BaseModel):
    report_id: str = Field(default_factory=_new_id)
    timestamp: datetime = Field(default_factory=_now)
    task_input: str
    selected_goal: str
    reasoning_summary: str
    response_style_notes: str
    confidence: float = 0.7
    motivation_factors: List[str] = Field(default_factory=list)
    memory_references: List[str] = Field(default_factory=list)
    final_output: str
