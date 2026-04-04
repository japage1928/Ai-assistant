#!/usr/bin/env python3
"""
Skippy AI Agent — Phase 1 CLI entrypoint.

Usage:
  python main.py run                   # interactive loop
  python main.py run --input "hello"   # single-shot input
  python main.py show-identity
  python main.py show-self-model
  python main.py show-personality
  python main.py show-motivations
  python main.py list-memories [--limit N] [--category CATEGORY]
  python main.py show-recent-reports [--limit N]
  python main.py reset-demo-state
"""

import argparse
import sys
from pathlib import Path

from agent_core.storage.database import Database
from agent_core.identity.identity_module import IdentityModule
from agent_core.memory.memory_module import MemoryModule
from agent_core.self_model.self_model_module import SelfModelModule
from agent_core.personality.personality_module import PersonalityModule
from agent_core.motivation.motivation_module import MotivationModule
from agent_core.reporting.reporting_module import ReportingModule
from agent_core.planning.planner import Planner
from agent_core.proactive.proactive_engine import ProactiveEngine

DB_PATH = "agent_state.db"

# ANSI colour helpers (gracefully degraded on non-ANSI terminals)
_USE_COLOUR = sys.stdout.isatty()


def _c(text: str, code: str) -> str:
    if not _USE_COLOUR:
        return text
    return f"\033[{code}m{text}\033[0m"


def cyan(t):   return _c(t, "36")
def green(t):  return _c(t, "32")
def yellow(t): return _c(t, "33")
def bold(t):   return _c(t, "1")
def dim(t):    return _c(t, "2")


# ---------------------------------------------------------------------------
# Agent bootstrap
# ---------------------------------------------------------------------------

def bootstrap(db_path: str = DB_PATH):
    """
    Initialise all modules, load or create persistent state, return Planner.
    """
    db = Database(db_path=db_path)

    identity_mod = IdentityModule(db)
    identity = identity_mod.load_or_init()

    memory_mod = MemoryModule(db)

    self_model_mod = SelfModelModule(db)
    self_model_mod.load_or_init(identity)

    personality_mod = PersonalityModule(db)
    personality_mod.load_or_init()

    motivation_mod = MotivationModule(db)
    motivation_mod.load_or_init()

    reporter = ReportingModule(db)

    proactive = ProactiveEngine(
        memory_mod=memory_mod,
        self_model_mod=self_model_mod,
        reporter=reporter,
    )

    planner = Planner(
        identity_mod=identity_mod,
        memory_mod=memory_mod,
        self_model_mod=self_model_mod,
        personality_mod=personality_mod,
        motivation_mod=motivation_mod,
        reporter=reporter,
        proactive=proactive,
    )

    return db, identity_mod, memory_mod, self_model_mod, personality_mod, motivation_mod, reporter, planner, proactive


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

def cmd_run(args):
    db, identity_mod, memory_mod, self_model_mod, personality_mod, motivation_mod, reporter, planner, proactive = bootstrap()
    identity = identity_mod.get()

    if args.input:
        # Single-shot mode
        response = planner.process(args.input)
        print(f"\n{bold(identity.name)}: {green(response)}\n")
        return

    # Interactive loop
    print(bold(f"\n=== {identity.name} v{identity.version} ==="))
    print(dim("Type your message. Enter 'quit' or 'exit' to stop.\n"))

    # Proactive session opener — fires if prior sessions exist
    opener = proactive.session_opener()
    if opener:
        print(f"{bold(identity.name)}: {green(opener)}\n")

    while True:
        try:
            user_input = input(f"{cyan('You')}: ").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{bold(identity.name)}: Catch you later!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            response = planner.process("bye")
            print(f"{bold(identity.name)}: {green(response)}\n")
            break

        response = planner.process(user_input)
        print(f"{bold(identity.name)}: {green(response)}\n")


def cmd_show_identity(args):
    db, identity_mod, *_ = bootstrap()
    identity = identity_mod.get()
    reporter = ReportingModule(db)
    print("\n" + reporter.describe_identity(identity) + "\n")


def cmd_show_self_model(args):
    db, identity_mod, memory_mod, self_model_mod, *_ = bootstrap()
    model = self_model_mod.get()
    reporter = ReportingModule(db)
    # Include self-awareness summary
    base = reporter.describe_self_model(model)
    awareness = self_model_mod.awareness_summary()
    print(f"\n{base}\n\nSelf-Awareness Summary:\n  {awareness}\n")


def cmd_show_personality(args):
    db, identity_mod, memory_mod, self_model_mod, personality_mod, *_ = bootstrap()
    personality = personality_mod.get()
    reporter = ReportingModule(db)
    print("\n" + reporter.describe_personality(personality) + "\n")


def cmd_show_motivations(args):
    db, identity_mod, memory_mod, self_model_mod, personality_mod, motivation_mod, reporter, planner, proactive = bootstrap()
    motivation = motivation_mod.get()
    print("\n" + reporter.describe_motivations(motivation) + "\n")


def cmd_check_in(args):
    db, identity_mod, memory_mod, self_model_mod, personality_mod, motivation_mod, reporter, planner, proactive = bootstrap()
    identity = identity_mod.get()
    print(f"\n{bold(identity.name)} says:\n")
    print(green(proactive.check_in_report()))


def cmd_list_memories(args):
    db, identity_mod, memory_mod, *_ = bootstrap()
    limit = getattr(args, "limit", 20)
    category = getattr(args, "category", None)
    memories = (
        memory_mod.recall_by_category(category, limit=limit)
        if category
        else memory_mod.recall_recent(limit=limit)
    )
    reporter = ReportingModule(db)
    total = memory_mod.total_count()
    print(f"\n{bold('Memory Entries')} (showing {len(memories)} of {total} total)\n")
    print(reporter.describe_memories(memories) + "\n")


def cmd_show_recent_reports(args):
    db, *_ = bootstrap()
    limit = getattr(args, "limit", 10)
    reporter = ReportingModule(db)
    reports = reporter.recent_reports(limit=limit)
    print(f"\n{bold('Recent Interaction Reports')}\n")
    print(reporter.describe_reports(reports) + "\n")


def cmd_reset_demo_state(args):
    confirm = input(
        yellow("WARNING: This will erase all agent state. Type 'yes' to confirm: ")
    ).strip()
    if confirm.lower() != "yes":
        print("Reset cancelled.")
        return
    db = Database(db_path=DB_PATH)
    db.reset_all()
    print(green("State reset. A fresh identity will be created on next run."))


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skippy",
        description="Skippy AI Agent — Phase 1 CLI",
    )
    parser.add_argument(
        "--db", default=DB_PATH, help="Path to SQLite database file"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # run
    run_p = subparsers.add_parser("run", help="Start the agent (interactive or single-shot)")
    run_p.add_argument("--input", "-i", type=str, default=None,
                       help="Single-shot input string (non-interactive)")
    run_p.set_defaults(func=cmd_run)

    # show-identity
    p = subparsers.add_parser("show-identity", help="Print the agent's identity profile")
    p.set_defaults(func=cmd_show_identity)

    # show-self-model
    p = subparsers.add_parser("show-self-model", help="Print the latest self-model snapshot")
    p.set_defaults(func=cmd_show_self_model)

    # show-personality
    p = subparsers.add_parser("show-personality", help="Print the personality profile")
    p.set_defaults(func=cmd_show_personality)

    # show-motivations
    p = subparsers.add_parser("show-motivations", help="Print the motivation profile")
    p.set_defaults(func=cmd_show_motivations)

    # list-memories
    lm_p = subparsers.add_parser("list-memories", help="List stored memory entries")
    lm_p.add_argument("--limit", "-n", type=int, default=20, help="Max entries to show")
    lm_p.add_argument("--category", "-c", type=str, default=None,
                      help="Filter by category (task/social/correction/etc.)")
    lm_p.set_defaults(func=cmd_list_memories)

    # show-recent-reports
    rr_p = subparsers.add_parser("show-recent-reports", help="Show recent interaction reports")
    rr_p.add_argument("--limit", "-n", type=int, default=10, help="Max reports to show")
    rr_p.set_defaults(func=cmd_show_recent_reports)

    # check-in
    p = subparsers.add_parser("check-in", help="Skippy proactively reports its current state")
    p.set_defaults(func=cmd_check_in)

    # reset-demo-state
    p = subparsers.add_parser("reset-demo-state", help="Erase all persisted state (demo/test only)")
    p.set_defaults(func=cmd_reset_demo_state)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    # Allow --db override to propagate
    global DB_PATH
    if hasattr(args, "db"):
        DB_PATH = args.db

    args.func(args)


if __name__ == "__main__":
    main()
