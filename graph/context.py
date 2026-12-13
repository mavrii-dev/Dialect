"""Prompt context builders.

Keeps prompts compact by sending a running summary plus only the most recent
turns. Internal analyses are included selectively and never shown to the user.
"""

from __future__ import annotations

import json
from typing import Any

from schemas.debate import TurnRecord
from schemas.evaluation import RoundEvaluation


def _load(model: type, data: Any):
    if data is None:
        return None
    if isinstance(data, model):
        return data
    try:
        return model.model_validate(data)
    except Exception:
        return None


def _clip(text: str, limit: int = 700) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _turns(state: dict) -> list[TurnRecord]:
    result: list[TurnRecord] = []
    for raw in state.get("turns", []) or []:
        turn = _load(TurnRecord, raw)
        if turn is not None:
            result.append(turn)
    return result


def unresolved_questions(state: dict) -> list[str]:
    questions: list[str] = []
    for raw in state.get("turns", []) or []:
        evaluation = _load(RoundEvaluation, (raw or {}).get("evaluation"))
        if evaluation:
            questions.extend(evaluation.unresolved_questions)
    questions.extend(state.get("unresolved_questions", []) or [])
    seen: set[str] = set()
    unique: list[str] = []
    for question in questions:
        key = question.strip().lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(question.strip())
    return unique[-10:]


def build_context(state: dict[str, Any], max_turns: int = 8) -> str:
    turns = _turns(state)
    lines: list[str] = []
    lines.append(f"TOPIC: {state.get('topic', '')}")
    topic_analysis = state.get("topic_analysis") or {}
    if topic_analysis.get("central_question"):
        lines.append(f"CENTRAL QUESTION: {topic_analysis['central_question']}")
    lines.append(f"MODE: {state.get('mode', 'adversarial')}")
    lines.append(f"ROUND: {state.get('round', 0)}")
    lines.append("")
    lines.append(f"USER'S POSITION: {state.get('user_position', '')}")
    lines.append(f"DIALECT'S CURRENT POSITION: {state.get('ai_position', '')}")
    initial_ai = state.get("initial_ai_position")
    if initial_ai and initial_ai != state.get("ai_position"):
        lines.append(f"DIALECT'S ORIGINAL POSITION: {initial_ai}")

    summary = (state.get("summary") or "").strip()
    if summary:
        lines.append("")
        lines.append("RUNNING SUMMARY OF EARLIER DEBATE:")
        lines.append(summary)

    if turns:
        lines.append("")
        lines.append(f"MOST RECENT ROUNDS (last {min(len(turns), max_turns)}):")
        for turn in turns[-max_turns:]:
            lines.append(f"- Round {turn.round}:")
            lines.append(f"  User argued: {_clip(turn.user_message, 500)}")
            ai_claims = " | ".join(c.claim for c in turn.plan.counterarguments[:3])
            if ai_claims:
                lines.append(f"  DIALECT argued: {_clip(ai_claims, 500)}")
            if turn.plan.concessions:
                lines.append("  DIALECT conceded: " + "; ".join(_clip(c, 220) for c in turn.plan.concessions))
            if turn.plan.position_changed and turn.plan.updated_position:
                lines.append(f"  DIALECT shifted position: {_clip(turn.plan.updated_position, 300)}")

    concessions = state.get("concessions", []) or []
    if concessions:
        lines.append("")
        lines.append("CONCESSIONS SO FAR:")
        for item in concessions[-6:]:
            lines.append(f"- [{item.get('side', 'ai')}] {_clip(item.get('point', ''), 240)} — {_clip(item.get('reason', ''), 240)}")

    changes = state.get("position_changes", []) or []
    if changes:
        lines.append("")
        lines.append("POSITION CHANGES:")
        for change in changes[-4:]:
            lines.append(
                f"- Round {change.get('round')}: {_clip(change.get('from_position', ''), 220)}"
                f" → {_clip(change.get('to_position', ''), 220)} ({_clip(change.get('reason', ''), 220)})"
            )

    questions = unresolved_questions(state)
    if questions:
        lines.append("")
        lines.append("UNRESOLVED QUESTIONS:")
        for question in questions[-6:]:
            lines.append(f"- {_clip(question, 240)}")

    return "\n".join(lines)


def build_transcript_for_summary(state: dict[str, Any], start: int, end: int) -> str:
    from langchain_core.messages import AIMessage, HumanMessage

    messages = state.get("messages", []) or []
    lines: list[str] = []
    for message in messages[start:end]:
        if isinstance(message, HumanMessage):
            lines.append(f"USER: {_clip(str(message.content), 800)}")
        elif isinstance(message, AIMessage):
            lines.append(f"DIALECT: {_clip(str(message.content), 800)}")
        else:
            lines.append(f"SYSTEM: {_clip(str(getattr(message, 'content', message)), 800)}")
    return "\n\n".join(lines)


def build_report_transcript(state: dict[str, Any], limit: int = 24) -> str:
    turns = _turns(state)
    if not turns:
        return "(no completed rounds)"
    lines: list[str] = []
    for turn in turns[-limit:]:
        lines.append(f"ROUND {turn.round} [{turn.mode.value}]")
        lines.append(f"USER: {_clip(turn.user_message, 900)}")
        lines.append(f"DIALECT: {_clip(turn.response, 900)}")
        if turn.plan.concessions:
            lines.append("DIALECT CONCEDED: " + "; ".join(_clip(c, 200) for c in turn.plan.concessions))
        if turn.plan.position_changed:
            lines.append(f"POSITION CHANGE: {_clip(turn.plan.updated_position or '', 300)}")
        lines.append("")
    return "\n".join(lines)


def build_report_analyses(state: dict[str, Any], limit: int = 10) -> str:
    turns = _turns(state)
    lines: list[str] = []
    for turn in turns[-limit:]:
        analysis = turn.analysis
        lines.append(
            f"Round {turn.round}: claim={_clip(analysis.main_claim, 280)}; "
            f"weaknesses={' / '.join(_clip(w, 160) for w in analysis.weaknesses[:3]) or 'none noted'}; "
            f"fallacies={', '.join(f.name for f in analysis.fallacies) or 'none'}"
        )
    return "\n".join(lines) or "(none)"


def build_report_evaluations(state: dict[str, Any], limit: int = 10) -> str:
    turns = _turns(state)
    lines: list[str] = []
    for turn in turns[-limit:]:
        evaluation = turn.evaluation
        if not evaluation:
            continue
        lines.append(
            f"Round {turn.round}: user overall={evaluation.user.overall}/10, "
            f"AI overall={evaluation.ai.overall}/10. {_clip(evaluation.assessment, 320)}"
        )
    return "\n".join(lines) or "(no evaluations)"


def dump_state(state: dict[str, Any]) -> str:
    """Serializable snapshot of non-message state for crash recovery."""
    snapshot = {
        key: value
        for key, value in state.items()
        if key not in {"messages"}
    }
    return json.dumps(snapshot, ensure_ascii=False, default=str)
