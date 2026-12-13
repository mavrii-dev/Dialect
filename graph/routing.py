"""Conditional routing for the debate graph.

Both routes are bounded: summarisation happens at most once between turns, and
an opponent revision can happen at most once per turn. This prevents loops.
"""

from __future__ import annotations

from typing import Literal

from config import Settings
from graph.state import DebateState


def needs_summary(state: DebateState, settings: Settings) -> bool:
    messages = state.get("messages", []) or []
    upto = int(state.get("summarized_upto", 0) or 0)
    keep = settings.summary_keep_last
    trigger = settings.summary_trigger_messages
    return len(messages) > trigger and (len(messages) - keep) > upto


def route_after_argument(
    state: DebateState, settings: Settings
) -> Literal["summarize", "opponent"]:
    return "summarize" if needs_summary(state, settings) else "opponent"


def route_after_critic(
    state: DebateState,
) -> Literal["opponent_revision", "response_generator"]:
    critique = state.get("critique") or {}
    revisions = int(state.get("revisions_this_turn", 0) or 0)
    if revisions >= 1:
        return "response_generator"
    if critique.get("needs_revision") and critique.get("revision_instructions"):
        return "opponent_revision"
    if critique.get("strawman_risk") == "high":
        return "opponent_revision"
    return "response_generator"
