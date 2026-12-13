"""Score aggregation and deterministic fallback reports.

The LLM judge produces per-round scores. This module averages them and can
build a complete report without the model, so /conclude still works if the
provider is unavailable.
"""

from __future__ import annotations

from typing import Any

from graph.context import unresolved_questions
from schemas.common import PositionPair, Verdict
from schemas.evaluation import (
    AggregateEvaluation,
    DebateReport,
    DimensionScores,
    RoundEvaluation,
    SideScore,
)

DIMENSIONS = (
    "logical_consistency",
    "evidence_quality",
    "relevance",
    "argument_strength",
    "objection_handling",
    "intellectual_honesty",
)


def _mean_dimensions(scores: list[SideScore]) -> DimensionScores:
    if not scores:
        return DimensionScores(**{name: 0 for name in DIMENSIONS})
    payload = {
        name: round(sum(getattr(score, name) for score in scores) / len(scores))
        for name in DIMENSIONS
    }
    return DimensionScores(**payload)


def aggregate_rounds(evaluations: list[RoundEvaluation]) -> AggregateEvaluation:
    if not evaluations:
        zeros = DimensionScores(**{name: 0 for name in DIMENSIONS})
        return AggregateEvaluation(
            rounds=0,
            user=zeros,
            ai=zeros,
            user_overall=0.0,
            ai_overall=0.0,
            note="No rounds were scored. There is not enough evidence for a comparative judgement.",
        )

    user_scores = [evaluation.user for evaluation in evaluations]
    ai_scores = [evaluation.ai for evaluation in evaluations]
    user_overall = round(sum(score.overall for score in user_scores) / len(user_scores), 1)
    ai_overall = round(sum(score.overall for score in ai_scores) / len(ai_scores), 1)
    return AggregateEvaluation(
        rounds=len(evaluations),
        user=_mean_dimensions(user_scores),
        ai=_mean_dimensions(ai_scores),
        user_overall=user_overall,
        ai_overall=ai_overall,
        note=f"Averages across {len(evaluations)} judged round(s).",
    )


def verdict_from_aggregate(aggregate: AggregateEvaluation) -> Verdict:
    if aggregate.rounds == 0:
        return Verdict.INSUFFICIENT_EVIDENCE
    difference = aggregate.user_overall - aggregate.ai_overall
    if abs(difference) < 1.0:
        return Verdict.COMPARABLE
    return Verdict.USER_STRONGER if difference > 0 else Verdict.AI_STRONGER


def _first(items: list[str], fallback: str) -> str:
    for item in items:
        if item.strip():
            return item.strip()
    return fallback


def fallback_report(
    *,
    topic: str,
    user_position: str,
    initial_ai_position: str,
    final_ai_position: str,
    session_state: dict[str, Any],
    evaluations: list[RoundEvaluation],
    concession_lines: list[str],
    position_change_lines: list[str],
    note: str = "",
) -> DebateReport:
    """Reasonably complete report assembled without an LLM call."""
    aggregate = aggregate_rounds(evaluations)
    verdict = verdict_from_aggregate(aggregate)

    turns = session_state.get("turns", []) or []
    if evaluations:
        best_user = max(evaluations, key=lambda e: e.user.overall)
        best_ai = max(evaluations, key=lambda e: e.ai.overall)
        strongest_user = best_user.strongest_user_argument
        strongest_ai = best_ai.strongest_ai_argument
    else:
        strongest_user = "Not available: no evaluated rounds."
        strongest_ai = "Not available: no evaluated rounds."

    user_weaknesses: list[str] = []
    ai_weaknesses: list[str] = []
    objections: list[str] = []
    for raw in turns:
        analysis = raw.get("analysis") or {}
        user_weaknesses.extend(analysis.get("weaknesses") or [])
        objections.extend(analysis.get("unanswered_objections") or [])
        critique = raw.get("critique") or {}
        ai_weaknesses.extend(critique.get("opponent_weaknesses") or [])
        objections.extend(critique.get("missed_objections") or [])

    weakest_user = _first(user_weaknesses, "No specific weakness was recorded.")
    weakest_ai = _first(ai_weaknesses, "No specific weakness was recorded.")

    questions = unresolved_questions(session_state)
    summary_scores = (
        f"Aggregate reasoning scores: user {aggregate.user_overall}/10, "
        f"DIALECT {aggregate.ai_overall}/10 across {aggregate.rounds} judged round(s)."
    )
    if note:
        summary_scores += f" {note}"

    if verdict == Verdict.INSUFFICIENT_EVIDENCE:
        assessment = (
            "The debate ended without enough judged rounds to support a comparative verdict. "
            "The transcript remains available for review."
        )
    else:
        assessment = (
            f"{verdict.label} The average scores differ by "
            f"{abs(aggregate.user_overall - aggregate.ai_overall):.1f} points; this is a "
            "reasoning-quality comparison, not a claim that one conclusion is certainly true."
        )

    return DebateReport(
        topic=topic,
        initial_positions=PositionPair(user=user_position, ai=initial_ai_position),
        final_positions=PositionPair(user=user_position, ai=final_ai_position),
        strongest_user_argument=strongest_user,
        strongest_ai_argument=strongest_ai,
        weakest_user_argument=weakest_user,
        weakest_ai_argument=weakest_ai,
        key_objections=objections[:8],
        concessions=concession_lines,
        unresolved_questions=questions,
        position_changes=position_change_lines,
        evaluation_summary=summary_scores,
        user_score=int(round(aggregate.user_overall)),
        ai_score=int(round(aggregate.ai_overall)),
        final_assessment=assessment,
        verdict=verdict,
    )
