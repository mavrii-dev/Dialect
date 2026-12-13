"""Agent prompt construction, typing, and schema validation tests."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from agents.argument_analyzer import ArgumentAnalyzer
from agents.base import to_json
from agents.judge import Judge
from agents.opponent import Opponent
from agents.response_generator import ResponseGenerator
from agents.topic_analyzer import TopicAnalyzer
from core.exceptions import StructuredOutputError
from schemas.common import DebateMode
from schemas.debate import ArgumentAnalysis, FallacyRecord, OpponentPlan, TopicAnalysis
from schemas.evaluation import SideScore
from tests.conftest import (
    FakeLLMClient,
    argument_analysis,
    critique,
    opponent_plan,
    round_evaluation,
)


def test_topic_analyzer_returns_schema_and_prompt_context():
    client = FakeLLMClient()
    result = TopicAnalyzer(client).analyze(
        "Rhino conservation ethics", "Legal trade could fund conservation."
    )

    assert isinstance(result, TopicAnalysis)
    assert client.structured_calls == ["TopicAnalysis"]
    assert client.roles == ["debater"]
    prompt = client.prompts[0][1]
    assert "Rhino conservation ethics" in prompt
    assert "Legal trade could fund conservation." in prompt


def test_argument_analyzer_uses_critic_role_and_steelman():
    client = FakeLLMClient()
    analyzer = ArgumentAnalyzer(client)
    result = analyzer.analyze(
        topic="Rhino trade",
        central_question="Should trade be legal?",
        user_position="Legalise it.",
        ai_position="Do not legalise it.",
        context="No prior rounds.",
        user_message="Legal sales would fund rangers.",
    )

    assert isinstance(result, ArgumentAnalysis)
    assert result.steelman
    assert client.roles == ["critic"]
    assert "Legal sales would fund rangers." in client.prompts[0][1]


def test_opponent_and_revision_include_prior_plan_and_critique():
    client = FakeLLMClient()
    opponent = Opponent(client)
    plan = opponent.plan(
        mode=DebateMode.ADVERSARIAL,
        context="No prior rounds.",
        analysis=argument_analysis(),
        user_message="Legal sales would fund rangers.",
    )
    assert isinstance(plan, OpponentPlan)

    opponent.revise(
        mode=DebateMode.SOCRATIC,
        context="No prior rounds.",
        analysis=argument_analysis(),
        previous_plan=plan,
        critique=critique(needs_revision=True, revision_instructions="Answer the objection."),
        user_message="Legal sales would fund rangers.",
    )

    revision_prompt = client.prompts[-1][1]
    assert "Answer the objection." in revision_prompt
    assert "Legal supply can expand demand." in revision_prompt
    assert "SOCRATIC" in revision_prompt


def test_judge_round_includes_round_number_and_returns_typed_score():
    client = FakeLLMClient(
        {type(round_evaluation()): round_evaluation(user_overall=9, ai_overall=6)}
    )
    evaluation = Judge(client).evaluate_round(
        round_number=3,
        context="Prior rounds.",
        user_message="Legal sales would fund rangers.",
        analysis=argument_analysis(),
        plan=opponent_plan(),
        ai_response="That funding claim needs evidence.",
        critique=critique(),
        prior_scores="None.",
    )

    assert evaluation.round == 3
    assert evaluation.user.overall == 9
    assert client.roles == ["judge"]
    assert "ROUND: 3" in client.prompts[0][1]


def test_response_generator_cleans_speaker_prefix_and_code_fence():
    generator = ResponseGenerator()
    assert generator.clean("DIALECT: The premise is too narrow.") == "The premise is too narrow."
    assert generator.clean("```\nA clean reply.\n```") == "A clean reply."

    messages = generator.compose_messages(
        mode=DebateMode.SOCRATIC,
        context="No prior rounds.",
        analysis=argument_analysis(),
        plan=opponent_plan(),
        critique=critique(),
        user_message="Legal sales would fund rangers.",
    )
    assert len(messages) == 2
    assert "SOCRATIC" in messages[0].content
    assert "Legal sales would fund rangers." in messages[1].content


def test_agent_structured_failures_propagate():
    client = FakeLLMClient()
    client.errors["ArgumentAnalysis"] = StructuredOutputError("bad JSON")
    with pytest.raises(StructuredOutputError):
        ArgumentAnalyzer(client).analyze(
            topic="Topic",
            central_question="Question?",
            user_position="User.",
            ai_position="AI.",
            context="None.",
            user_message="Argument.",
        )


def test_schema_bounds_are_enforced():
    with pytest.raises(ValidationError):
        SideScore(**{**round_evaluation().user.model_dump(), "overall": 11})
    with pytest.raises(ValidationError):
        FallacyRecord(name="ad hominem", explanation="Attack", confidence=1.5)
    with pytest.raises(ValidationError):
        FallacyRecord(name="ad hominem", explanation="Attack", confidence=-0.1)


def test_to_json_is_compact_and_serialises_models():
    analysis = argument_analysis()
    payload = to_json(analysis)
    assert "\n" not in payload
    assert '"steelman"' in payload
    assert json.loads(payload) == analysis.model_dump(mode="json")
