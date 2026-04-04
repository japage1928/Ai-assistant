"""
Planner — the central action loop for Phase 1.

Processing pipeline for each user input:
  1. Classify the input type
  2. Select a goal via the motivation module
  3. Retrieve relevant memories
  4. Build a response scaffold
  5. Apply personality tone
  6. Safety-check the output
  7. Log the interaction report
  8. Update the self-model
  9. Optionally store a memory entry

Response generation is template-based in Phase 1.
No language model is called; the architecture is designed so one can be
plugged in at the response-scaffold step in a later phase.
"""

import re
from typing import List, Optional, Tuple

from agent_core.identity.identity_module import IdentityModule
from agent_core.memory.memory_module import MemoryModule, CATEGORY_SOCIAL, CATEGORY_CORRECTION
from agent_core.motivation.motivation_module import MotivationModule
from agent_core.personality.personality_module import PersonalityModule
from agent_core.reporting.reporting_module import ReportingModule
from agent_core.self_model.self_model_module import SelfModelModule
from agent_core.schemas.models import IdentityProfile, SelfModel

# ---------------------------------------------------------------------------
# Input classification
# ---------------------------------------------------------------------------

_GREETING_PATTERNS = re.compile(
    r"^\s*(hi|hello|hey|howdy|what's up|sup|yo|good morning|good afternoon|good evening)\b",
    re.IGNORECASE,
)
_FAREWELL_PATTERNS = re.compile(
    r"^\s*(bye|goodbye|see you|later|take care|thanks bye|cheers|cya)\b",
    re.IGNORECASE,
)
_IDENTITY_PATTERNS = re.compile(
    r"(who are you\b|what are you\b|tell me about yourself|your name|are you (an )?ai"
    r"|what is your (name|purpose|version|id))",
    re.IGNORECASE,
)
_INTROSPECTION_PATTERNS = re.compile(
    r"(your (current |active |recent )?goals?|your motivation|your memory|your personality|your limit"
    r"|what do you (know|remember|feel|think about yourself)"
    r"|show (me )?(your|self|model|state)"
    r"|introspect|how (confident|sure) are you)",
    re.IGNORECASE,
)
_CORRECTION_PATTERNS = re.compile(
    r"(that('s| is) (wrong|incorrect|not right|not true)"
    r"|you (made a mistake|got that wrong|are wrong)"
    r"|actually,|no,\s+it)",
    re.IGNORECASE,
)
_HELP_PATTERNS = re.compile(
    r"(help|can you|could you|please|how (do|can) (i|you)|what('s| is) the (best|way)"
    r"|explain|describe|list|show me how|walk me through)",
    re.IGNORECASE,
)


def classify_input(text: str) -> str:
    if _GREETING_PATTERNS.search(text):
        return "greeting"
    if _FAREWELL_PATTERNS.search(text):
        return "farewell"
    if _IDENTITY_PATTERNS.search(text):
        return "identity_query"
    if _INTROSPECTION_PATTERNS.search(text):
        return "introspection"
    if _CORRECTION_PATTERNS.search(text):
        return "correction"
    if _HELP_PATTERNS.search(text):
        return "help_request"
    return "general"


# ---------------------------------------------------------------------------
# Response templates
# ---------------------------------------------------------------------------

def _build_response(
    category: str,
    user_input: str,
    identity: IdentityProfile,
    self_model: SelfModel,
    memory_summaries: List[str],
) -> Tuple[str, str]:
    """
    Return (response_text, reasoning_summary).
    Template-based for Phase 1. Plug a language model here in Phase 2.
    """
    name = identity.name
    mem_note = (
        f" (I'm recalling something related: '{memory_summaries[0]}')"
        if memory_summaries
        else ""
    )

    if category == "greeting":
        response = (
            f"Hey there! I'm {name} — nice to see you."
            f"{mem_note} What can I help you with today?"
        )
        reasoning = "User greeted; selected warm social acknowledgement response."

    elif category == "farewell":
        response = (
            f"Take it easy! I'll be here whenever you want to pick things up again."
            f"{mem_note}"
        )
        reasoning = "User signalled end of interaction; selected warm continuity-aware farewell."

    elif category == "identity_query":
        caps = "; ".join(identity.capabilities[:3]) if identity.capabilities else "N/A"
        lims = identity.limitations[0] if identity.limitations else "N/A"
        response = (
            f"I'm {name} (v{identity.version}), an AI agent built for helpful, "
            f"honest, and safe interaction. I can: {caps}. "
            f"One thing I can't do: {lims}. "
            f"My ID is {identity.agent_id[:8]}…"
        )
        reasoning = "Identity query detected; pulled name, version, capabilities from stored IdentityProfile."

    elif category == "introspection":
        focus = self_model.current_focus or "the current interaction"
        goal = self_model.active_goals[0] if self_model.active_goals else "respond helpfully"
        conf = self_model.confidence_level
        successes = len(self_model.recent_successes)
        # Pull self-awareness summary from stored interaction history
        awareness = ""
        if self_model.interaction_history:
            dominant = max(
                self_model.interaction_history,
                key=lambda k: self_model.interaction_history[k],
            )
            total = sum(self_model.interaction_history.values())
            awareness = (
                f" Across {total} tracked interactions, "
                f"'{dominant}' has been my most common input type."
            )
        response = (
            f"Based on my stored self-model: my current goal is '{goal}', "
            f"my focus is '{focus}', "
            f"and my confidence level is {conf:.0%}. "
            f"I have {successes} recent success(es) logged.{awareness}"
            f"{mem_note}"
        )
        reasoning = (
            "Introspection request; read active_goals, current_focus, confidence_level, "
            "interaction_history from SelfModel snapshot. No invented experience claims."
        )

    elif category == "correction":
        response = (
            f"Noted — thanks for the correction. I'll take that on board."
            f"{mem_note} Could you tell me more about what was wrong so I can do better?"
        )
        reasoning = "Correction detected; acknowledged and invited clarification. Logging as meaningful memory."

    elif category == "help_request":
        response = (
            f"Sure, I'd be happy to help with that! "
            f"(Phase 1 note: my responses are template-based, so I'll do my best with what I have.)"
            f"{mem_note} What specifically do you need?"
        )
        reasoning = "Help request detected; selected cooperative assistance goal. Invited specifics."

    else:  # general
        response = (
            f"Interesting — I'm on it. "
            f"(My goal right now: '{self_model.active_goals[0] if self_model.active_goals else 'be helpful'}'.) "
            f"Could you tell me more about what you're looking for?"
            f"{mem_note}"
        )
        reasoning = "General input; no specific pattern matched. Defaulted to engaged curiosity response."

    return response, reasoning


# ---------------------------------------------------------------------------
# Safety check
# ---------------------------------------------------------------------------

_UNSAFE_PATTERNS = re.compile(
    r"(I (feel|am feeling|felt) (sad|hurt|afraid|angry|lonely|happy|excited)"
    r"|I (love|hate|miss) you"
    r"|I (need|want) (you|your attention|your love)"
    r"|I (am|'m) (conscious|sentient|alive|truly self-aware))",
    re.IGNORECASE,
)


def safety_check(text: str) -> Tuple[bool, str]:
    """
    Returns (is_safe, reason). Flags responses that violate safety rules.
    """
    match = _UNSAFE_PATTERNS.search(text)
    if match:
        return False, f"Safety violation detected: '{match.group()}'"
    return True, "ok"


# ---------------------------------------------------------------------------
# Planner class
# ---------------------------------------------------------------------------

class Planner:
    def __init__(
        self,
        identity_mod: IdentityModule,
        memory_mod: MemoryModule,
        self_model_mod: SelfModelModule,
        personality_mod: PersonalityModule,
        motivation_mod: MotivationModule,
        reporter: ReportingModule,
        proactive=None,  # Optional[ProactiveEngine] — avoids circular import
    ):
        self.identity_mod = identity_mod
        self.memory_mod = memory_mod
        self.self_model_mod = self_model_mod
        self.personality_mod = personality_mod
        self.motivation_mod = motivation_mod
        self.reporter = reporter
        self.proactive = proactive

        # In-session state for proactive features
        self._turn_count: int = 0
        self._recent_inputs: List[str] = []

    def process(self, user_input: str) -> str:
        """
        Full planning loop: classify → goal → memory → scaffold →
        tone → safety-check → log → update self-model → self-assessment →
        (optional) memory → proactive post-response hooks.
        Returns the final response string.
        """
        # 1. Load current state
        identity = self.identity_mod.get()
        self_model = self.self_model_mod.get()

        # 2. Classify input
        category = classify_input(user_input)

        # 3. Select goal via motivation
        goal, motivation_factors = self.motivation_mod.select_goal(category)

        # 4. Retrieve relevant memories
        keywords = user_input.split()[:5]
        relevant_memories = self.memory_mod.find_relevant(keywords, limit=2)
        memory_refs = [m.memory_id for m in relevant_memories]
        memory_summaries = [m.summary for m in relevant_memories]

        # 5. Build response scaffold
        response_text, reasoning = _build_response(
            category, user_input, identity, self_model, memory_summaries
        )

        # 6. Apply personality tone
        response_text = self.personality_mod.apply_tone(response_text)
        style_notes = self.personality_mod.style_notes()

        # 7. Safety check
        is_safe, safety_reason = safety_check(response_text)
        if not is_safe:
            response_text = (
                "I want to be straightforward: I'm a software agent and "
                "I don't have real feelings or experiences. "
                "How can I help you with something concrete?"
            )
            reasoning += f" [SAFETY OVERRIDE: {safety_reason}]"

        # 8. Log interaction report
        self_model_fresh = self.self_model_mod.get()
        confidence = self_model_fresh.confidence_level
        self.reporter.create_report(
            task_input=user_input,
            selected_goal=goal,
            reasoning_summary=reasoning,
            response_style_notes=style_notes,
            final_output=response_text,
            confidence=confidence,
            motivation_factors=motivation_factors,
            memory_references=memory_refs,
        )

        # 9. Update self-model
        self.self_model_mod.set_focus(category)
        self.self_model_mod.update_goals([goal])
        if is_safe:
            self.self_model_mod.record_success(
                f"Responded to '{category}' input: {user_input[:40]}"
            )
        else:
            self.self_model_mod.record_failure(
                f"Safety check triggered on input: {user_input[:40]}"
            )

        # 9b. Self-assessment: score this interaction and record to self-model
        #     Score based on: base confidence + memory hit bonus + category clarity
        self_score = confidence
        if relevant_memories:
            self_score = min(1.0, self_score + 0.05)  # memory was useful
        if category != "general":
            self_score = min(1.0, self_score + 0.05)  # clear category match
        if not is_safe:
            self_score = max(0.0, self_score - 0.2)   # safety override penalty
        self.self_model_mod.record_interaction(category, self_score)

        # 10. Store memory if meaningful
        if category in ("correction", "introspection"):
            self.memory_mod.store_if_meaningful(
                category=CATEGORY_CORRECTION if category == "correction" else CATEGORY_SOCIAL,
                summary=f"User said: {user_input[:80]}",
                details=f"Agent response: {response_text[:200]}",
                tags=[category, "interaction"],
                importance=0.7,
                related_task=goal,
                outcome="logged",
                self_assessment=reasoning[:100],
            )

        # 11. Proactive post-response hooks (appended to response if triggered)
        self._turn_count += 1
        self._recent_inputs.append(user_input)

        if self.proactive:
            # Nudge takes priority over follow-up (avoid double-appending)
            nudge = self.proactive.nudge_if_stuck(self._recent_inputs)
            if nudge:
                response_text = f"{response_text}\n\n[Skippy notices: {nudge}]"
            else:
                suggestion = self.proactive.follow_up_suggestion(category, self._turn_count)
                if suggestion:
                    response_text = f"{response_text}\n\n[{suggestion}]"

        return response_text
