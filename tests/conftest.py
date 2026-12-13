"""Shared test fixtures and a fully mocked LLM client (no network)."""

from __future__ import annotations

from typing import Any

import pytest

from config import Settings
from core.engine import DebateEngine
from schemas.common import DebateMode
from schemas.auto_debate import AutoSpeech, AutoVerdict
from schemas.debate import (
    ArgumentAnalysis,
    CounterArgument,
    Critique,
    EvidenceRecord,
    FallacyRecord,
    OpponentPlan,
    TopicAnalysis,
)
from schemas.evaluation import (
    DebateReport,
    RoundEvaluation,
    SideScore,
)


def topic_analysis(**overrides: Any) -> TopicAnalysis:
    payload = dict(
        topic="Rhino conservation ethics",
        central_question="Should rhino horn trade be legalised to fund conservation?",
        domain="ethics and conservation policy",
        ambiguities=["What counts as a regulated market?"],
        user_position_summary="Legal trade could fund conservation.",
        ai_position="Legalising rhino horn trade is unlikely to fund conservation reliably and risks increasing demand.",
        ai_position_rationale="Legal supply can sustain and expand demand, and enforcement is hard.",
        key_issues=["demand effects", "enforcement", "funding reliability"],
        opening_statement=(
            "Legalising trade sounds pragmatic, but a legal market may sustain demand rather than "
            "displace poaching. What evidence shows the revenue would reach conservation?"
        ),
    )
    payload.update(overrides)
    return TopicAnalysis(**payload)


def argument_analysis(**overrides: Any) -> ArgumentAnalysis:
    payload = dict(
        main_claim="Legal trade would divert money to conservation.",
        premises=["Poaching is driven by high prices.", "Legal sales could capture that revenue."],
        evidence=[
            EvidenceRecord(
                claim="Legal sales could capture revenue",
                evidence="Some regulated wildlife markets generate fees.",
                quality="weak",
                note="No conservation-specific figure given.",
            )
        ],
        assumptions=["Demand stays constant under legalisation."],
        contradictions=[],
        fallacies=[
            FallacyRecord(
                name="false dilemma",
                explanation="Assumes either legal trade or no funding.",
                excerpt="either legalise or lose the rhinos",
                confidence=0.6,
            )
        ],
        unanswered_objections=["How would legal supply avoid expanding demand?"],
        strengths=["Clear funding rationale."],
        weaknesses=["Assumes revenue reaches conservation."],
        steelman="A well-regulated market could capture poaching revenue and fund protection.",
    )
    payload.update(overrides)
    return ArgumentAnalysis(**payload)


def opponent_plan(**overrides: Any) -> OpponentPlan:
    payload = dict(
        counterarguments=[
            CounterArgument(
                claim="Legal supply can expand demand.",
                reasoning="Lower prices and legitimacy may attract new buyers.",
                targets_user_claim="Legal sales capture existing demand.",
                evidence="Alcohol and tobacco legal markets show demand expansion.",
            )
        ],
        concessions=["Poaching is indeed price-sensitive."],
        concession_reason="Price signals do affect poaching pressure.",
        objections_to_user=["What prevents legal supply from expanding total demand?"],
        argument_outline=["Acknowledge price sensitivity", "Explain demand expansion", "Ask about safeguards"],
        updated_position=None,
        position_changed=False,
        needs_deeper_analysis=False,
    )
    payload.update(overrides)
    return OpponentPlan(**payload)


def critique(**overrides: Any) -> Critique:
    payload = dict(
        opponent_strengths=["Engages the funding claim."],
        opponent_weaknesses=["Demand-expansion claim is asserted too broadly."],
        user_strengths=["Clear funding rationale."],
        user_weaknesses=["No evidence revenue reaches conservation."],
        strawman_risk="none",
        missed_objections=[],
        concession_opportunities=[],
        consistency_issues=[],
        needs_revision=False,
        revision_instructions="",
    )
    payload.update(overrides)
    return Critique(**payload)


def side_score(overall: int = 7, **overrides: Any) -> SideScore:
    payload = dict(
        logical_consistency=7,
        evidence_quality=6,
        relevance=8,
        argument_strength=7,
        objection_handling=6,
        intellectual_honesty=8,
        overall=overall,
        rationale="Solid reasoning with some unsupported claims.",
    )
    payload.update(overrides)
    return SideScore(**payload)


def round_evaluation(round_number: int = 1, user_overall: int = 7, ai_overall: int = 8, **overrides: Any) -> RoundEvaluation:
    payload = dict(
        round=round_number,
        user=side_score(user_overall),
        ai=side_score(ai_overall),
        assessment="DIALECT engaged the funding argument but overstated demand expansion.",
        strongest_user_argument="Legal revenue could fund conservation.",
        strongest_ai_argument="Legal supply may expand demand.",
        unresolved_questions=["Would revenue actually reach conservation?"],
        user_concessions=[],
    )
    payload.update(overrides)
    return RoundEvaluation(**payload)


def debate_report(**overrides: Any) -> DebateReport:
    payload = dict(
        topic="Rhino conservation ethics",
        initial_positions={
            "user": "Legal trade could fund conservation.",
            "ai": "Legal trade risks expanding demand.",
        },
        final_positions={
            "user": "Legal trade could fund conservation.",
            "ai": "Legal trade risks expanding demand.",
        },
        strongest_user_argument="Revenue could be redirected to conservation.",
        strongest_ai_argument="Legal supply may expand demand.",
        weakest_user_argument="No evidence revenue reaches conservation.",
        weakest_ai_argument="Demand-expansion claim was broad.",
        key_objections=["How is revenue audited?"],
        concessions=["Poaching is price-sensitive."],
        unresolved_questions=["Would revenue reach conservation?"],
        position_changes=[],
        evaluation_summary="Average: user 7.0, DIALECT 8.0.",
        user_score=7,
        ai_score=8,
        final_assessment="DIALECT had a slight edge on evidence handling.",
        verdict="ai_stronger",
    )
    payload.update(overrides)
    return DebateReport(**payload)


def auto_speech(**overrides: Any) -> AutoSpeech:
    payload = dict(
        side="pro",
        phase="opening",
        round=1,
        headline="Legal markets can outcompete poachers.",
        argument=(
            "A regulated market can redirect existing demand into legal supply and use the "
            "revenue for protection. Prohibition has failed for decades."
        ),
        evidence=["Regulated wildlife markets can generate conservation fees."],
        concession="",
    )
    payload.update(overrides)
    return AutoSpeech(**payload)


def auto_verdict(**overrides: Any) -> AutoVerdict:
    payload = dict(
        winner="pro",
        pro_score=8,
        con_score=6,
        rationale="PRO offered the clearer mechanism and answered the enforcement objection.",
        decisive_factor="PRO explained how revenue could be audited; CON only doubted it.",
        strongest_pro="Legal supply can capture existing demand.",
        strongest_con="Legal markets can become laundering channels.",
        key_clashes=["Whether legal supply expands demand."],
    )
    payload.update(overrides)
    return AutoVerdict(**payload)


def default_responses() -> dict[type, Any]:
    return {
        TopicAnalysis: topic_analysis(),
        ArgumentAnalysis: argument_analysis(),
        OpponentPlan: opponent_plan(),
        Critique: critique(),
        RoundEvaluation: round_evaluation(),
        DebateReport: debate_report(),
        AutoSpeech: auto_speech(),
        AutoVerdict: auto_verdict(),
    }


class FakeLLMClient:
    """Drop-in replacement for LLMClient used by unit and graph tests."""

    def __init__(self, responses: dict[type, Any] | None = None, *, text_response: str | None = None) -> None:
        self.responses = default_responses()
        if responses:
            self.responses.update(responses)
        self.text_response = text_response or "Condensed debate summary."
        self.structured_calls: list[str] = []
        self.text_calls: list[str] = []
        self.invoke_calls: list[str] = []
        self.prompts: list[tuple[str, str]] = []
        self.errors: dict[str, Exception] = {}
        self.roles: list[str] = []
        self.invoke_text = "I disagree with the premise, but your funding point deserves a serious answer."

    def reset_models(self) -> None:  # pragma: no cover - interface parity
        return None

    def _next(self, container: list[str]) -> str:
        if len(container) > 1:
            return container.pop(0)
        return container[0]

    def structured(self, role, schema, system, prompt):
        name = schema.__name__
        self.structured_calls.append(name)
        self.roles.append(role)
        self.prompts.append((name, prompt))
        if name in self.errors:
            raise self.errors[name]
        value = self.responses[schema]
        if callable(value):
            value = value()
        elif isinstance(value, list):
            value = value.pop(0) if len(value) > 1 else value[0]
        value = value.model_copy(deep=True)
        if name == "RoundEvaluation":
            import re

            match = re.search(r"ROUND:\s*(\d+)", prompt)
            if match:
                value = value.model_copy(update={"round": int(match.group(1))})
        elif name == "DebateReport":
            import re

            match = re.search(r"(?m)^TOPIC:\s*(.+)$", prompt)
            if match:
                value = value.model_copy(update={"topic": match.group(1).strip()})
        return value

    def text(self, role, system, prompt):
        self.text_calls.append(role)
        self.roles.append(role)
        self.prompts.append(("text", system + "\n" + prompt))
        if isinstance(self.text_response, list):
            return self.text_response.pop(0) if len(self.text_response) > 1 else self.text_response[0]
        return self.text_response

    def invoke(self, role, messages):
        self.invoke_calls.append(role)
        self.roles.append(role)
        self.prompts.append(("response", str(messages[-1].content) if messages else ""))
        if "response_generator" in self.errors:
            raise self.errors["response_generator"]
        if callable(self.invoke_text):
            return self.invoke_text(messages)
        return self.invoke_text


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        groq_api_key="test-key",
        groq_model="test-model",
        groq_temperature=0.7,
        data_dir=tmp_path,
        database_path=tmp_path / "dialect.db",
        checkpoint_path=tmp_path / "checkpoints.db",
        log_path=tmp_path / "dialect.log",
        streaming=False,
        max_retries=2,
        json_retries=1,
        summary_trigger_messages=40,
        summary_keep_last=8,
        max_context_turns=6,
    )


@pytest.fixture
def fake_client() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture
def engine(settings, fake_client):
    engine = DebateEngine(settings, client=fake_client)
    yield engine
    engine.close()


def make_session(engine, fake_client=None):
    return engine.create_debate(
        "Rhino conservation ethics",
        "Legal trade could fund conservation.",
        DebateMode.ADVERSARIAL,
    )
