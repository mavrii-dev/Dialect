"""Core debate-domain schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from schemas.common import DebateMode, DebateStatus, Side
from schemas.evaluation import RoundEvaluation


class TopicAnalysis(BaseModel):
    """Initial framing of the debate produced by the Topic Analyzer."""

    model_config = ConfigDict(extra="ignore")

    topic: str = Field(description="A concise, neutral restatement of the topic.")
    central_question: str = Field(description="The single central question the debate turns on.")
    domain: str = Field(description="The relevant field or fields (e.g. ethics, economics, law).")
    ambiguities: list[str] = Field(
        default_factory=list,
        description="Terms or assumptions in the topic that are vague or contested.",
    )
    user_position_summary: str = Field(description="A fair summary of the user's stated position.")
    ai_position: str = Field(
        description="DIALECT's opposing position, stated as a clear, defensible thesis."
    )
    ai_position_rationale: str = Field(description="Why this is the strongest opposing position.")
    key_issues: list[str] = Field(
        default_factory=list,
        description="The three to six issues most likely to decide the debate.",
    )
    opening_statement: str = Field(
        description="A short, natural opening challenge (2-4 sentences) from DIALECT."
    )


class EvidenceRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    claim: str = Field(description="The claim this evidence supports.")
    evidence: str = Field(description="The evidence, example, or source cited.")
    quality: Literal["strong", "moderate", "weak", "unsupported"] = Field(
        description="Assessed quality of the evidence."
    )
    note: str = Field(default="", description="Brief caveat about the evidence.")


class FallacyRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(description="Name of the fallacy, if genuinely applicable.")
    explanation: str = Field(description="Why this is a fallacy in this specific case.")
    excerpt: str = Field(default="", description="The relevant phrase or claim, quoted briefly.")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class ArgumentAnalysis(BaseModel):
    """Analysis of one user argument."""

    model_config = ConfigDict(extra="ignore")

    main_claim: str = Field(description="The user's central claim in one sentence.")
    premises: list[str] = Field(default_factory=list, description="Supporting premises.")
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    fallacies: list[FallacyRecord] = Field(
        default_factory=list,
        description="Only include fallacies that genuinely apply; an empty list is fine.",
    )
    unanswered_objections: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    steelman: str = Field(
        description="The strongest fair reconstruction of the user's argument, in 2-4 sentences."
    )


class CounterArgument(BaseModel):
    model_config = ConfigDict(extra="ignore")

    claim: str = Field(description="DIALECT's counter-claim.")
    reasoning: str = Field(description="The reasoning connecting premises to the claim.")
    targets_user_claim: str = Field(description="Which user claim or premise this answers.")
    evidence: str = Field(default="", description="Evidence, example, or counterexample used.")


class OpponentPlan(BaseModel):
    """DIALECT's internal plan for the current round."""

    model_config = ConfigDict(extra="ignore")

    counterarguments: list[CounterArgument] = Field(
        default_factory=list, description="Two to four strong, non-strawman counterarguments."
    )
    concessions: list[str] = Field(
        default_factory=list,
        description="Specific points DIALECT genuinely concedes, each with a short reason. Empty if none.",
    )
    concession_reason: str = Field(
        default="", description="A one-sentence explanation if any concession is made."
    )
    objections_to_user: list[str] = Field(
        default_factory=list, description="Sharp objections or questions the user must answer."
    )
    argument_outline: list[str] = Field(
        default_factory=list, description="Ordered outline the final response should follow."
    )
    updated_position: str | None = Field(
        default=None,
        description="If DIALECT's overall position should change, the new position; otherwise null.",
    )
    position_changed: bool = Field(default=False)
    needs_deeper_analysis: bool = Field(default=False)


class Critique(BaseModel):
    """Independent critic assessment of both sides."""

    model_config = ConfigDict(extra="ignore")

    opponent_strengths: list[str] = Field(default_factory=list)
    opponent_weaknesses: list[str] = Field(default_factory=list)
    user_strengths: list[str] = Field(default_factory=list)
    user_weaknesses: list[str] = Field(default_factory=list)
    strawman_risk: Literal["none", "low", "medium", "high"] = "none"
    missed_objections: list[str] = Field(default_factory=list)
    concession_opportunities: list[str] = Field(default_factory=list)
    consistency_issues: list[str] = Field(default_factory=list)
    needs_revision: bool = Field(default=False)
    revision_instructions: str = Field(default="")


class PositionChange(BaseModel):
    model_config = ConfigDict(extra="ignore")

    round: int = Field(ge=1)
    from_position: str
    to_position: str
    reason: str


class TurnRecord(BaseModel):
    """Everything worth remembering about a single debate round."""

    model_config = ConfigDict(extra="ignore")

    round: int = Field(ge=1)
    mode: DebateMode
    user_message: str
    analysis: ArgumentAnalysis
    plan: OpponentPlan
    critique: Critique
    evaluation: RoundEvaluation | None = None
    response: str = ""


class DebateSession(BaseModel):
    """Lightweight session handle used by the CLI and engine."""

    model_config = ConfigDict(extra="ignore")

    id: str
    topic: str
    user_position: str
    ai_position: str
    initial_ai_position: str
    mode: DebateMode
    status: DebateStatus
    round: int = 0
    opening_statement: str = ""
    created_at: str = ""
    updated_at: str = ""

    @property
    def short_id(self) -> str:
        return self.id[:8]

    @property
    def is_active(self) -> bool:
        return self.status == DebateStatus.ACTIVE


class ConcessionEntry(BaseModel):
    """A persisted concession joined with its round."""

    model_config = ConfigDict(extra="ignore")

    side: Side
    point: str
    reason: str
    round: int = 0
