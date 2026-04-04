"""
SQLite persistence layer.
All agent state is serialised to / deserialised from this single database.
JSON columns hold list/dict fields; scalar columns hold primitive values.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from agent_core.schemas.models import (
    IdentityProfile,
    MemoryEntry,
    MotivationProfile,
    PersonalityProfile,
    SelfModel,
    InteractionReport,
)

_DT_FMT = "%Y-%m-%dT%H:%M:%S.%f"


def _dt_str(dt: datetime) -> str:
    return dt.strftime(_DT_FMT)


def _parse_dt(s: str) -> datetime:
    try:
        return datetime.strptime(s, _DT_FMT)
    except ValueError:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S")


class Database:
    """Thin wrapper around a SQLite connection for agent state storage."""

    def __init__(self, db_path: str = "agent_state.db"):
        self.db_path = Path(db_path)
        self._init_schema()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS identity_profiles (
                agent_id        TEXT PRIMARY KEY,
                name            TEXT NOT NULL,
                created_at      TEXT NOT NULL,
                version         TEXT NOT NULL,
                core_directives TEXT NOT NULL,
                capabilities    TEXT NOT NULL,
                limitations     TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS memory_entries (
                memory_id      TEXT PRIMARY KEY,
                timestamp      TEXT NOT NULL,
                category       TEXT NOT NULL,
                summary        TEXT NOT NULL,
                details        TEXT NOT NULL,
                tags           TEXT NOT NULL,
                importance     REAL NOT NULL,
                related_task   TEXT,
                outcome        TEXT,
                self_assessment TEXT
            );

            CREATE TABLE IF NOT EXISTS self_model_snapshots (
                id                   INTEGER PRIMARY KEY AUTOINCREMENT,
                saved_at             TEXT NOT NULL,
                active_goals         TEXT NOT NULL,
                active_commitments   TEXT NOT NULL,
                known_capabilities   TEXT NOT NULL,
                known_limitations    TEXT NOT NULL,
                recent_successes     TEXT NOT NULL,
                recent_failures      TEXT NOT NULL,
                confidence_level     REAL NOT NULL,
                current_focus        TEXT,
                notes                TEXT NOT NULL,
                interaction_history  TEXT NOT NULL DEFAULT '{}',
                category_scores      TEXT NOT NULL DEFAULT '{}',
                detected_gaps        TEXT NOT NULL DEFAULT '[]'
            );

            CREATE TABLE IF NOT EXISTS personality_profiles (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                label            TEXT NOT NULL,
                tone_traits      TEXT NOT NULL,
                warmth_level     TEXT NOT NULL,
                playfulness_level TEXT NOT NULL,
                optimism_level   TEXT NOT NULL,
                humor_style      TEXT NOT NULL,
                formality_level  TEXT NOT NULL,
                social_initiative TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS motivation_profiles (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                helpfulness_drive  TEXT NOT NULL,
                rapport_drive      TEXT NOT NULL,
                cooperation_drive  TEXT NOT NULL,
                curiosity_drive    TEXT NOT NULL,
                continuity_drive   TEXT NOT NULL,
                safety_priority    TEXT NOT NULL,
                truth_priority     TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS interaction_logs (
                report_id           TEXT PRIMARY KEY,
                timestamp           TEXT NOT NULL,
                task_input          TEXT NOT NULL,
                selected_goal       TEXT NOT NULL,
                reasoning_summary   TEXT NOT NULL,
                response_style_notes TEXT NOT NULL,
                confidence          REAL NOT NULL,
                motivation_factors  TEXT NOT NULL,
                memory_references   TEXT NOT NULL,
                final_output        TEXT NOT NULL
            );
            """)
        # Migrate existing databases that pre-date the self-awareness columns
        self._migrate()

    def _migrate(self) -> None:
        """Add columns introduced after initial schema without breaking existing data."""
        migrations = [
            ("self_model_snapshots", "interaction_history", "TEXT NOT NULL DEFAULT '{}'"),
            ("self_model_snapshots", "category_scores",     "TEXT NOT NULL DEFAULT '{}'"),
            ("self_model_snapshots", "detected_gaps",       "TEXT NOT NULL DEFAULT '[]'"),
        ]
        with self._conn() as conn:
            for table, column, col_def in migrations:
                try:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")
                except Exception:
                    pass  # column already exists

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------

    def save_identity(self, profile: IdentityProfile) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO identity_profiles
                    (agent_id, name, created_at, version,
                     core_directives, capabilities, limitations)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile.agent_id,
                    profile.name,
                    _dt_str(profile.created_at),
                    profile.version,
                    json.dumps(profile.core_directives),
                    json.dumps(profile.capabilities),
                    json.dumps(profile.limitations),
                ),
            )

    def load_identity(self) -> Optional[IdentityProfile]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM identity_profiles LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return IdentityProfile(
            agent_id=row["agent_id"],
            name=row["name"],
            created_at=_parse_dt(row["created_at"]),
            version=row["version"],
            core_directives=json.loads(row["core_directives"]),
            capabilities=json.loads(row["capabilities"]),
            limitations=json.loads(row["limitations"]),
        )

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------

    def save_memory(self, entry: MemoryEntry) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO memory_entries
                    (memory_id, timestamp, category, summary, details,
                     tags, importance, related_task, outcome, self_assessment)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.memory_id,
                    _dt_str(entry.timestamp),
                    entry.category,
                    entry.summary,
                    entry.details,
                    json.dumps(entry.tags),
                    entry.importance,
                    entry.related_task,
                    entry.outcome,
                    entry.self_assessment,
                ),
            )

    def load_memories(
        self,
        limit: int = 50,
        category: Optional[str] = None,
    ) -> List[MemoryEntry]:
        query = "SELECT * FROM memory_entries"
        params: list = []
        if category:
            query += " WHERE category = ?"
            params.append(category)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            MemoryEntry(
                memory_id=r["memory_id"],
                timestamp=_parse_dt(r["timestamp"]),
                category=r["category"],
                summary=r["summary"],
                details=r["details"],
                tags=json.loads(r["tags"]),
                importance=r["importance"],
                related_task=r["related_task"],
                outcome=r["outcome"],
                self_assessment=r["self_assessment"],
            )
            for r in rows
        ]

    def count_memories(self) -> int:
        with self._conn() as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM memory_entries"
            ).fetchone()[0]

    # ------------------------------------------------------------------
    # Self-model
    # ------------------------------------------------------------------

    def save_self_model(self, model: SelfModel) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO self_model_snapshots
                    (saved_at, active_goals, active_commitments,
                     known_capabilities, known_limitations,
                     recent_successes, recent_failures,
                     confidence_level, current_focus, notes,
                     interaction_history, category_scores, detected_gaps)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _dt_str(datetime.utcnow()),
                    json.dumps(model.active_goals),
                    json.dumps(model.active_commitments),
                    json.dumps(model.known_capabilities),
                    json.dumps(model.known_limitations),
                    json.dumps(model.recent_successes),
                    json.dumps(model.recent_failures),
                    model.confidence_level,
                    model.current_focus,
                    model.notes,
                    json.dumps(model.interaction_history),
                    json.dumps(model.category_scores),
                    json.dumps(model.detected_gaps),
                ),
            )

    def load_self_model(self) -> Optional[SelfModel]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM self_model_snapshots ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return SelfModel(
            active_goals=json.loads(row["active_goals"]),
            active_commitments=json.loads(row["active_commitments"]),
            known_capabilities=json.loads(row["known_capabilities"]),
            known_limitations=json.loads(row["known_limitations"]),
            recent_successes=json.loads(row["recent_successes"]),
            recent_failures=json.loads(row["recent_failures"]),
            confidence_level=row["confidence_level"],
            current_focus=row["current_focus"],
            notes=row["notes"],
            interaction_history=json.loads(row["interaction_history"] or "{}"),
            category_scores=json.loads(row["category_scores"] or "{}"),
            detected_gaps=json.loads(row["detected_gaps"] or "[]"),
        )

    # ------------------------------------------------------------------
    # Personality
    # ------------------------------------------------------------------

    def save_personality(self, profile: PersonalityProfile) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO personality_profiles
                    (label, tone_traits, warmth_level, playfulness_level,
                     optimism_level, humor_style, formality_level,
                     social_initiative)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile.label,
                    json.dumps(profile.tone_traits),
                    profile.warmth_level,
                    profile.playfulness_level,
                    profile.optimism_level,
                    profile.humor_style,
                    profile.formality_level,
                    profile.social_initiative,
                ),
            )

    def load_personality(self) -> Optional[PersonalityProfile]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM personality_profiles ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return PersonalityProfile(
            label=row["label"],
            tone_traits=json.loads(row["tone_traits"]),
            warmth_level=row["warmth_level"],
            playfulness_level=row["playfulness_level"],
            optimism_level=row["optimism_level"],
            humor_style=row["humor_style"],
            formality_level=row["formality_level"],
            social_initiative=row["social_initiative"],
        )

    # ------------------------------------------------------------------
    # Motivation
    # ------------------------------------------------------------------

    def save_motivation(self, profile: MotivationProfile) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO motivation_profiles
                    (helpfulness_drive, rapport_drive, cooperation_drive,
                     curiosity_drive, continuity_drive,
                     safety_priority, truth_priority)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile.helpfulness_drive,
                    profile.rapport_drive,
                    profile.cooperation_drive,
                    profile.curiosity_drive,
                    profile.continuity_drive,
                    profile.safety_priority,
                    profile.truth_priority,
                ),
            )

    def load_motivation(self) -> Optional[MotivationProfile]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM motivation_profiles ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return MotivationProfile(
            helpfulness_drive=row["helpfulness_drive"],
            rapport_drive=row["rapport_drive"],
            cooperation_drive=row["cooperation_drive"],
            curiosity_drive=row["curiosity_drive"],
            continuity_drive=row["continuity_drive"],
            safety_priority=row["safety_priority"],
            truth_priority=row["truth_priority"],
        )

    # ------------------------------------------------------------------
    # Interaction logs
    # ------------------------------------------------------------------

    def save_report(self, report: InteractionReport) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO interaction_logs
                    (report_id, timestamp, task_input, selected_goal,
                     reasoning_summary, response_style_notes, confidence,
                     motivation_factors, memory_references, final_output)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.report_id,
                    _dt_str(report.timestamp),
                    report.task_input,
                    report.selected_goal,
                    report.reasoning_summary,
                    report.response_style_notes,
                    report.confidence,
                    json.dumps(report.motivation_factors),
                    json.dumps(report.memory_references),
                    report.final_output,
                ),
            )

    def load_reports(self, limit: int = 10) -> List[InteractionReport]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM interaction_logs ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            InteractionReport(
                report_id=r["report_id"],
                timestamp=_parse_dt(r["timestamp"]),
                task_input=r["task_input"],
                selected_goal=r["selected_goal"],
                reasoning_summary=r["reasoning_summary"],
                response_style_notes=r["response_style_notes"],
                confidence=r["confidence"],
                motivation_factors=json.loads(r["motivation_factors"]),
                memory_references=json.loads(r["memory_references"]),
                final_output=r["final_output"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Reset (for demo / testing)
    # ------------------------------------------------------------------

    def reset_all(self) -> None:
        """Drop and recreate all tables. Destructive — demo/test use only."""
        with self._conn() as conn:
            conn.executescript("""
                DROP TABLE IF EXISTS identity_profiles;
                DROP TABLE IF EXISTS memory_entries;
                DROP TABLE IF EXISTS self_model_snapshots;
                DROP TABLE IF EXISTS personality_profiles;
                DROP TABLE IF EXISTS motivation_profiles;
                DROP TABLE IF EXISTS interaction_logs;
            """)
        self._init_schema()
