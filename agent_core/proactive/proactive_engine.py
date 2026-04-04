"""
Proactive engine — generates unprompted output grounded in stored state.

Proactive behaviours implemented:
1. session_opener()       — context-aware greeting referencing prior sessions
2. follow_up_suggestion() — post-response suggestion based on input category
3. nudge_if_stuck()       — detects repeated short inputs and offers help
4. detect_patterns()      — surfaces repeated memory tags
5. check_in_report()      — full unprompted status report (CLI command)

All output is derived from stored data. Nothing is invented.
"""

import collections
from datetime import datetime, timezone
from typing import List, Optional

from agent_core.memory.memory_module import MemoryModule
from agent_core.reporting.reporting_module import ReportingModule
from agent_core.self_model.self_model_module import SelfModelModule

# Minimum memory entries before pattern detection fires
_PATTERN_MIN_MEMORIES = 5
# Tag must appear this many times to be surfaced as a pattern
_PATTERN_THRESHOLD = 3
# Follow-up fires every N turns (not on every response — that would be annoying)
_FOLLOWUP_INTERVAL = 3
# Input word count <= this is considered "short"
_SHORT_INPUT_WORDS = 3
# How many of the last N inputs must be short to trigger a nudge
_NUDGE_WINDOW = 4
_NUDGE_MIN_SHORT = 3


def _time_ago(dt: datetime) -> str:
    """Human-readable time delta from dt to now."""
    now = datetime.utcnow()
    # Make both naive UTC for comparison
    if dt.tzinfo is not None:
        dt = dt.replace(tzinfo=None)
    delta = now - dt
    seconds = int(delta.total_seconds())
    if seconds < 60:
        return "just now"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} minute{'s' if minutes != 1 else ''} ago"
    hours = minutes // 60
    if hours < 24:
        return f"{hours} hour{'s' if hours != 1 else ''} ago"
    days = hours // 24
    return f"{days} day{'s' if days != 1 else ''} ago"


# Follow-up suggestion templates keyed by input category
_FOLLOWUP_TEMPLATES = {
    "help_request":   "Want me to break that down further, or look at it from a different angle?",
    "correction":     "Is there a pattern to what I keep getting wrong? Worth logging that.",
    "introspection":  "Anything about how I'm operating you'd like to adjust?",
    "identity_query": "Curious about anything else — my motivations, memory, or personality config?",
    "general":        "We could dig deeper on this — what aspect matters most to you?",
    "greeting":       None,  # no follow-up on greetings
    "farewell":       None,  # no follow-up on farewells
}


class ProactiveEngine:
    def __init__(
        self,
        memory_mod: MemoryModule,
        self_model_mod: SelfModelModule,
        reporter: ReportingModule,
    ):
        self.memory_mod = memory_mod
        self.self_model_mod = self_model_mod
        self.reporter = reporter

        # In-session state (not persisted — resets on restart)
        self._nudge_fired: bool = False

    # ------------------------------------------------------------------
    # 1. Session opener
    # ------------------------------------------------------------------

    def session_opener(self) -> Optional[str]:
        """
        Generate a context-aware opening message at the start of a session.
        Returns None if this is the very first session (no prior data).
        """
        reports = self.reporter.recent_reports(limit=10)
        if not reports:
            return None  # first-ever session — let the normal banner handle it

        most_recent = reports[0]
        ago = _time_ago(most_recent.timestamp)

        model = self.self_model_mod.get()
        total = self.self_model_mod.total_interactions()
        confidence_pct = f"{model.confidence_level:.0%}"

        recent_memories = self.memory_mod.recall_recent(limit=2)
        memory_note = ""
        if recent_memories:
            memory_note = f" I remember we talked about: '{recent_memories[0].summary}'."

        dominant = self.self_model_mod.dominant_category()
        pattern_note = ""
        if dominant and total > 4:
            pattern_note = f" Looks like '{dominant}' has been our main mode lately."

        return (
            f"Welcome back! Last time we spoke {ago}.{memory_note}"
            f" My confidence is at {confidence_pct} across {total} interactions tracked."
            f"{pattern_note} What are we working on today?"
        )

    # ------------------------------------------------------------------
    # 2. Follow-up suggestion
    # ------------------------------------------------------------------

    def follow_up_suggestion(self, category: str, turn_count: int) -> Optional[str]:
        """
        Return a follow-up suggestion string every _FOLLOWUP_INTERVAL turns,
        or None if not applicable for this category or turn.
        """
        if turn_count % _FOLLOWUP_INTERVAL != 0:
            return None
        template = _FOLLOWUP_TEMPLATES.get(category)
        if not template:
            return None

        # Also check for a memory pattern to add context
        pattern = self.detect_patterns()
        if pattern:
            return f"{template} ({pattern})"
        return template

    # ------------------------------------------------------------------
    # 3. Nudge when stuck
    # ------------------------------------------------------------------

    def nudge_if_stuck(self, recent_inputs: List[str]) -> Optional[str]:
        """
        If the user has sent several very short inputs in a row, proactively
        offer a different kind of help. Fires at most once per session.
        """
        if self._nudge_fired:
            return None
        if len(recent_inputs) < _NUDGE_WINDOW:
            return None

        short_count = sum(
            1 for inp in recent_inputs[-_NUDGE_WINDOW:]
            if len(inp.split()) <= _SHORT_INPUT_WORDS
        )
        if short_count < _NUDGE_MIN_SHORT:
            return None

        self._nudge_fired = True
        model = self.self_model_mod.get()
        weakest = self.self_model_mod.weakest_category()
        tip = ""
        if weakest:
            tip = f" (I tend to be weakest on '{weakest}' inputs, fyi.)"
        return (
            f"I notice we've been keeping things brief — are you looking for a "
            f"different kind of help, or would it be useful if I suggested something?{tip}"
        )

    # ------------------------------------------------------------------
    # 4. Pattern detection from memory tags
    # ------------------------------------------------------------------

    def detect_patterns(self) -> Optional[str]:
        """
        Scan recent memory tags for repeated themes. Returns a short
        observation string if a pattern clears the threshold, else None.
        """
        if self.memory_mod.total_count() < _PATTERN_MIN_MEMORIES:
            return None

        memories = self.memory_mod.recall_recent(limit=50)
        all_tags: List[str] = []
        for m in memories:
            all_tags.extend(m.tags)

        if not all_tags:
            return None

        counts = collections.Counter(all_tags)
        # Exclude generic tags that appear in every entry
        _NOISE_TAGS = {"interaction", "task", "social"}
        top = [
            (tag, count)
            for tag, count in counts.most_common(3)
            if tag not in _NOISE_TAGS and count >= _PATTERN_THRESHOLD
        ]
        if not top:
            return None

        tag, count = top[0]
        return f"I notice '{tag}' has come up {count} times in my memory — recurring theme?"

    # ------------------------------------------------------------------
    # 5. Check-in report (CLI command output)
    # ------------------------------------------------------------------

    def check_in_report(self) -> str:
        """
        Generate a full unprompted status report from stored state.
        Used by the `check-in` CLI command.
        """
        model = self.self_model_mod.get()
        reports = self.reporter.recent_reports(limit=5)
        memories = self.memory_mod.recall_recent(limit=3)

        # --- What I remember ---
        mem_lines = []
        if memories:
            for m in memories:
                ts = m.timestamp.strftime("%Y-%m-%d %H:%M")
                mem_lines.append(f"  [{ts}] {m.summary}")
        else:
            mem_lines.append("  (no memories stored yet)")

        # --- What I'm focused on ---
        goal = model.active_goals[0] if model.active_goals else "respond helpfully"
        focus = model.current_focus or "nothing specific"
        conf = f"{model.confidence_level:.0%}"
        awareness = self.self_model_mod.awareness_summary()

        # --- What I could help with (inferred from recent report categories) ---
        recent_categories = []
        for r in reports:
            # Extract category from goal string
            for cat in ["help_request", "introspection", "correction", "greeting", "general"]:
                if cat.replace("_", " ") in r.selected_goal:
                    recent_categories.append(cat)
                    break
        help_note = ""
        if recent_categories:
            from collections import Counter
            top_cat = Counter(recent_categories).most_common(1)[0][0]
            help_note = f"  Recently most useful for: {top_cat.replace('_', ' ')} interactions."
        else:
            help_note = "  Ready to help with questions, tasks, introspection, or just a chat."

        gaps = model.detected_gaps
        gap_note = f"\n  Detected gap: {gaps[-1]}" if gaps else ""

        return (
            f"=== Skippy Check-In ===\n\n"
            f"WHAT I REMEMBER:\n"
            + "\n".join(mem_lines) + "\n\n"
            f"WHAT I'M FOCUSED ON:\n"
            f"  Current goal   : {goal}\n"
            f"  Current focus  : {focus}\n"
            f"  Confidence     : {conf}\n"
            f"  Self-awareness : {awareness}{gap_note}\n\n"
            f"WHAT I COULD HELP WITH:\n"
            f"{help_note}\n"
            f"  Ask me anything — or try 'show-self-model' for full state details.\n"
        )
