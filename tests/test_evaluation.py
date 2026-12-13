"""Scoring, concessions, position changes, and conclusion tests."""

from __future__ import annotations

from core.exceptions import StructuredOutputError
from core.scoring import aggregate_rounds, fallback_report, verdict_from_aggregate
from schemas.common import Verdict
from schemas.debate import OpponentPlan
from tests.conftest import (
    FakeLLMClient,
    opponent_plan,
    round_evaluation,
    topic_analysis,
)


def test_aggregate_rounds_averages_dimensions_and_overall():
    evaluations = [
        round_evaluation(round_number=1, user_overall=6, ai_overall=8),
        round_evaluation(round_number=2, user_overall=8, ai_overall=7),
    ]
    aggregate = aggregate_rounds(evaluations)

    assert aggregate.rounds == 2
    assert aggregate.user_overall == 7.0
    assert aggregate.ai_overall == 7.5
    assert aggregate.user.logical_consistency == 7
    assert verdict_from_aggregate(aggregate) == Verdict.COMPARABLE


def test_verdict_thresholds():
    assert verdict_from_aggregate(aggregate_rounds([])) == Verdict.INSUFFICIENT_EVIDENCE
    clear_user = aggregate_rounds([round_evaluation(user_overall=9, ai_overall=6)])
    clear_ai = aggregate_rounds([round_evaluation(user_overall=5, ai_overall=9)])
    close = aggregate_rounds([round_evaluation(user_overall=7, ai_overall=7)])
    assert verdict_from_aggregate(clear_user) == Verdict.USER_STRONGER
    assert verdict_from_aggregate(clear_ai) == Verdict.AI_STRONGER
    assert verdict_from_aggregate(close) == Verdict.COMPARABLE


def test_fallback_report_without_evaluations_is_insufficient():
    report = fallback_report(
        topic="Topic",
        user_position="User side",
        initial_ai_position="AI initial",
        final_ai_position="AI final",
        session_state={"turns": []},
        evaluations=[],
        concession_lines=[],
        position_change_lines=[],
    )
    assert report.verdict == Verdict.INSUFFICIENT_EVIDENCE
    assert report.user_score == 0
    assert report.ai_score == 0


def test_conclusion_falls_back_when_report_model_fails(engine, fake_client):
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    engine.turn(session, "Legal sales would fund rangers.")
    fake_client.errors["DebateReport"] = StructuredOutputError("report unavailable")

    report = engine.conclude(session)

    assert report.verdict == Verdict.AI_STRONGER
    assert report.user_score == 7
    assert report.ai_score == 8
    assert "Generated locally" in report.evaluation_summary
    assert engine.repo.require_debate(session.id).report is not None


def test_no_evaluations_forces_insufficient_evidence(engine, fake_client):
    fake_client.errors["RoundEvaluation"] = StructuredOutputError("judge unavailable")
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    result = engine.turn(session, "Legal sales would fund rangers.")
    assert result.evaluation is None

    report = engine.conclude(session)
    assert report.verdict == Verdict.INSUFFICIENT_EVIDENCE
    assert engine.get_scores(session).aggregate.rounds == 0


def test_user_and_ai_concessions_are_tracked_and_deduped(engine, fake_client):
    evaluation = round_evaluation(user_concessions=["The user accepted the demand risk."])
    fake_client.responses[type(evaluation)] = evaluation
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    engine.turn(session, "First argument.")
    engine.turn(session, "Second argument.")

    rows = engine.concessions(session)
    ai_points = [row for row in rows if row.side == "ai"]
    user_points = [row for row in rows if row.side == "user"]
    assert len(ai_points) == 1  # same AI concession repeated across rounds is deduped
    assert len(user_points) == 1
    assert user_points[0].point == "The user accepted the demand risk."


def test_position_change_updates_session_and_state(engine, fake_client):
    fake_client.responses[OpponentPlan] = opponent_plan(
        position_changed=True,
        updated_position="Legal trade might work only with strict demand controls.",
        concession_reason="The demand-expansion evidence was stronger than expected.",
    )
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    original = session.ai_position
    result = engine.turn(session, "Strong demand evidence.")

    assert result.position_changed is True
    assert session.ai_position != original
    assert "demand controls" in session.ai_position
    state = engine.get_state(session)
    assert len(state["position_changes"]) == 1
    assert engine.repo.require_debate(session.id).ai_position == session.ai_position


def test_score_summary_exposes_latest_and_average(engine):
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    engine.turn(session, "First argument.")
    engine.turn(session, "Second argument.")
    summary = engine.get_scores(session)
    assert summary.latest is not None
    assert summary.latest.round == 2
    assert summary.aggregate.rounds == 2
    assert summary.aggregate.user_overall == 7.0


def test_topic_analysis_is_available_for_report(engine):
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    record = engine.repo.require_debate(session.id)
    assert session.opening_statement
    assert record.state["topic_analysis"]["central_question"]
    assert topic_analysis().central_question
