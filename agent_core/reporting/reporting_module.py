"""
Reporting module — creates and stores InteractionReport records,
and provides grounded introspective summaries.

All introspective output is backed by stored state only.
No invented experience claims.
"""

from typing import List, Optional

from agent_core.schemas.models import (
    IdentityProfile,
    InteractionReport,
    MemoryEntry,
    MotivationProfile,
    PersonalityProfile,
    SelfModel,
)
from agent_core.storage.database import Database


class ReportingModule:
    def __init__(self, db: Database):
        self.db = db

    def create_report(
        self,
        task_input: str,
        selected_goal: str,
        reasoning_summary: str,
        response_style_notes: str,
        final_output: str,
        confidence: float,
        motivation_factors: List[str],
        memory_references: Optional[List[str]] = None,
    ) -> InteractionReport:
        report = InteractionReport(
            task_input=task_input,
            selected_goal=selected_goal,
            reasoning_summary=reasoning_summary,
            response_style_notes=response_style_notes,
            final_output=final_output,
            confidence=confidence,
            motivation_factors=motivation_factors,
            memory_references=memory_references or [],
        )
        self.db.save_report(report)
        return report

    def recent_reports(self, limit: int = 10) -> List[InteractionReport]:
        return self.db.load_reports(limit=limit)

    # ------------------------------------------------------------------
    # Grounded introspective summaries
    # Each method returns a string derived exclusively from stored state.
    # ------------------------------------------------------------------

    def describe_identity(self, identity: IdentityProfile) -> str:
        directives = "\n  - ".join(identity.core_directives)
        caps = "\n  - ".join(identity.capabilities)
        lims = "\n  - ".join(identity.limitations)
        return (
            f"Identity\n"
            f"  name       : {identity.name}\n"
            f"  agent_id   : {identity.agent_id}\n"
            f"  version    : {identity.version}\n"
            f"  created_at : {identity.created_at.strftime('%Y-%m-%d %H:%M:%S UTC')}\n\n"
            f"Core directives:\n  - {directives}\n\n"
            f"Capabilities:\n  - {caps}\n\n"
            f"Limitations:\n  - {lims}"
        )

    def describe_self_model(self, model: SelfModel) -> str:
        def fmt(lst: List[str]) -> str:
            return ("\n  - ".join(lst)) if lst else "(none recorded)"

        # Interaction history summary
        if model.interaction_history:
            total = sum(model.interaction_history.values())
            hist_lines = ", ".join(
                f"{cat}={count}"
                for cat, count in sorted(
                    model.interaction_history.items(), key=lambda x: x[1], reverse=True
                )
            )
            history_str = f"{hist_lines} (total={total})"
        else:
            history_str = "(none yet)"

        # Category scores
        if model.category_scores:
            score_lines = ", ".join(
                f"{cat}={score:.2f}"
                for cat, score in sorted(
                    model.category_scores.items(), key=lambda x: x[1], reverse=True
                )
            )
        else:
            score_lines = "(none yet)"

        gaps = "\n  - ".join(model.detected_gaps) if model.detected_gaps else "(none detected)"

        return (
            f"Self-Model Snapshot\n"
            f"  confidence_level : {model.confidence_level:.2f}\n"
            f"  current_focus    : {model.current_focus or 'none'}\n\n"
            f"Active goals:\n  - {fmt(model.active_goals)}\n\n"
            f"Active commitments:\n  - {fmt(model.active_commitments)}\n\n"
            f"Recent successes:\n  - {fmt(model.recent_successes)}\n\n"
            f"Recent failures:\n  - {fmt(model.recent_failures)}\n\n"
            f"Interaction history: {history_str}\n\n"
            f"Category self-scores: {score_lines}\n\n"
            f"Detected capability gaps:\n  - {gaps}\n\n"
            f"Notes: {model.notes or 'none'}"
        )

    def describe_personality(self, personality: PersonalityProfile) -> str:
        traits = ", ".join(personality.tone_traits) if personality.tone_traits else "none"
        return (
            f"Personality Profile  [{personality.label}]\n"
            f"  tone_traits      : {traits}\n"
            f"  warmth           : {personality.warmth_level}\n"
            f"  playfulness      : {personality.playfulness_level}\n"
            f"  optimism         : {personality.optimism_level}\n"
            f"  humor_style      : {personality.humor_style}\n"
            f"  formality        : {personality.formality_level}\n"
            f"  social_initiative: {personality.social_initiative}"
        )

    def describe_motivations(self, motivation: MotivationProfile) -> str:
        return (
            f"Motivation Profile\n"
            f"  helpfulness_drive : {motivation.helpfulness_drive}\n"
            f"  rapport_drive     : {motivation.rapport_drive}\n"
            f"  cooperation_drive : {motivation.cooperation_drive}\n"
            f"  curiosity_drive   : {motivation.curiosity_drive}\n"
            f"  continuity_drive  : {motivation.continuity_drive}\n"
            f"  safety_priority   : {motivation.safety_priority}\n"
            f"  truth_priority    : {motivation.truth_priority}"
        )

    def describe_memories(self, memories: List[MemoryEntry]) -> str:
        if not memories:
            return "No memory entries found."
        lines = []
        for i, m in enumerate(memories, 1):
            ts = m.timestamp.strftime("%Y-%m-%d %H:%M")
            tags = ", ".join(m.tags) if m.tags else "—"
            lines.append(
                f"{i}. [{ts}] [{m.category}] (importance={m.importance:.1f})\n"
                f"   {m.summary}\n"
                f"   tags: {tags}"
            )
        return "\n\n".join(lines)

    def describe_reports(self, reports: List[InteractionReport]) -> str:
        if not reports:
            return "No interaction reports found."
        lines = []
        for r in reports:
            ts = r.timestamp.strftime("%Y-%m-%d %H:%M:%S")
            lines.append(
                f"[{ts}] goal={r.selected_goal}\n"
                f"  input   : {r.task_input[:80]}\n"
                f"  output  : {r.final_output[:80]}\n"
                f"  confidence={r.confidence:.2f}"
            )
        return "\n\n".join(lines)
