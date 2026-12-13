"""Typed LangGraph state for DIALECT."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def merge_turns(left: list[dict], right: list[dict]) -> list[dict]:
    """Append turn records but cap state growth (old turns live in SQLite)."""
    combined = (left or []) + (right or [])
    return combined[-80:]


class DebateState(TypedDict, total=False):
    # Identity
    debate_id: str
    topic: str
    user_position: str
    ai_position: str
    initial_ai_position: str
    mode: str

    # Turn control
    round: int
    revisions_this_turn: int
    needs_revision: bool

    # Conversation (checkpointed through LangGraph)
    messages: Annotated[list[AnyMessage], add_messages]

    # Framing / memory
    topic_analysis: dict[str, Any] | None
    summary: str
    summarized_upto: int

    # Current-turn structured artifacts
    user_message: str
    analysis: dict[str, Any] | None
    plan: dict[str, Any] | None
    critique: dict[str, Any] | None
    evaluation: dict[str, Any] | None
    final_response: str

    # Accumulated records
    turns: Annotated[list[dict], merge_turns]
    concessions: Annotated[list[dict], operator.add]
    position_changes: Annotated[list[dict], operator.add]
    unresolved_questions: list[str]


def empty_state() -> DebateState:
    return {
        "debate_id": "",
        "topic": "",
        "user_position": "",
        "ai_position": "",
        "initial_ai_position": "",
        "mode": "adversarial",
        "round": 0,
        "revisions_this_turn": 0,
        "needs_revision": False,
        "messages": [],
        "topic_analysis": None,
        "summary": "",
        "summarized_upto": 0,
        "user_message": "",
        "analysis": None,
        "plan": None,
        "critique": None,
        "evaluation": None,
        "final_response": "",
        "turns": [],
        "concessions": [],
        "position_changes": [],
        "unresolved_questions": [],
    }
