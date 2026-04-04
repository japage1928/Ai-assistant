"""
Memory module — stores and retrieves autobiographical memory entries.

Meaningful interactions that trigger a new memory entry:
- new preference learned
- useful task completed
- failure or uncertainty
- repeated user theme
- correction from user
- socially significant interaction
"""

from datetime import datetime
from typing import List, Optional

from agent_core.schemas.models import MemoryEntry
from agent_core.storage.database import Database

# Categories used to classify memory entries
CATEGORY_TASK = "task"
CATEGORY_PREFERENCE = "preference"
CATEGORY_CORRECTION = "correction"
CATEGORY_SOCIAL = "social"
CATEGORY_FAILURE = "failure"
CATEGORY_UNCERTAINTY = "uncertainty"


def _is_meaningful(category: str, importance: float) -> bool:
    """
    Decide whether an interaction merits storing a dedicated memory entry.
    Threshold kept deliberately low in Phase 1 — refine in later phases.
    """
    meaningful_categories = {
        CATEGORY_CORRECTION,
        CATEGORY_PREFERENCE,
        CATEGORY_FAILURE,
        CATEGORY_UNCERTAINTY,
        CATEGORY_SOCIAL,
    }
    return category in meaningful_categories or importance >= 0.6


class MemoryModule:
    def __init__(self, db: Database):
        self.db = db

    def store(self, entry: MemoryEntry) -> MemoryEntry:
        """Persist a memory entry unconditionally."""
        self.db.save_memory(entry)
        return entry

    def store_if_meaningful(
        self,
        category: str,
        summary: str,
        details: str = "",
        tags: Optional[List[str]] = None,
        importance: float = 0.5,
        related_task: Optional[str] = None,
        outcome: Optional[str] = None,
        self_assessment: Optional[str] = None,
    ) -> Optional[MemoryEntry]:
        """
        Only create and store a memory if the interaction qualifies as meaningful.
        Returns the MemoryEntry if stored, None otherwise.
        """
        if not _is_meaningful(category, importance):
            return None

        entry = MemoryEntry(
            category=category,
            summary=summary,
            details=details,
            tags=tags or [],
            importance=importance,
            related_task=related_task,
            outcome=outcome,
            self_assessment=self_assessment,
        )
        return self.store(entry)

    def recall_recent(self, limit: int = 5) -> List[MemoryEntry]:
        """Return the most recent memory entries."""
        return self.db.load_memories(limit=limit)

    def recall_by_category(
        self, category: str, limit: int = 10
    ) -> List[MemoryEntry]:
        return self.db.load_memories(limit=limit, category=category)

    def total_count(self) -> int:
        return self.db.count_memories()

    def find_relevant(
        self, keywords: List[str], limit: int = 3
    ) -> List[MemoryEntry]:
        """
        Naive keyword match against summary and tags.
        Phase 1 uses linear scan; swap for vector search in later phases.
        """
        all_entries = self.db.load_memories(limit=200)
        scored: List[tuple] = []
        for entry in all_entries:
            score = 0
            combined = (entry.summary + " " + " ".join(entry.tags)).lower()
            for kw in keywords:
                if kw.lower() in combined:
                    score += 1
            if score > 0:
                scored.append((score, entry))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:limit]]
