"""Scoring and final-report schemas.

Scores measure reasoning quality (consistency, evidence, relevance, etc.),
not whether the judge agrees with the conclusion.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from schemas.common import PositionPair, Verdict


class DimensionScores(BaseModel):
    """Per-dimension reasoning scores on a 0-10 scale."""

    model_config = ConfigDict(extra="ignore")

    logical_consistency: int = Field(ge=0, le=10, description="Internal consistency of the reasoning.")
    evidence_quality: int = Field(ge=0, le=10, description="Use of relevant, credible evidence.")
    relevance: int = Field(ge=0, le=10, description="How directly the arguments address the central question.")
    argument_strength: int = Field(ge=0, le=10, description="Overall force of the arguments.")
    objection_handling: int = Field(ge=0, le=10, description="How well opposing objections are answered.")
    intellectual_honesty: int = Field(ge=0, le=10, description="Fairness, candor, and willingness to concede.")


class SideScore(DimensionScores):
    overall: int = Field(ge=0, le=10, description="Overall reasoning-quality score.")
    rationale: str = Field(description="Brief explanation of the score, with no hidden chain-of-thought.")


class RoundEvaluation(BaseModel):
    """Impartial evaluation of one debate round."""

    model_config = ConfigDict(extra="ignore")

    round: int = Field(ge=1, description="The round being evaluated.")
    user: SideScore = Field(description="Evaluation of the user's latest argument.")
    ai: SideScore = Field(description="Evaluation of DIALECT's latest argument.")
    assessment: str = Field(description="Two to four sentence impartial assessment of the round.")
    strongest_user_argument: str = Field(description="The user's strongest argument this round.")
    strongest_ai_argument: str = Field(description="DIALECT's strongest argument this round.")
    unresolved_questions: list[str] = Field(
        default_factory=list,
        description="Questions or objections neither side has resolved.",
    )
    user_concessions: list[str] = Field(
        default_factory=list,
        description="Points the user appeared to concede this round, if any.",
    )


class AggregateEvaluation(BaseModel):
    """Average scores across all judged rounds."""

    model_config = ConfigDict(extra="ignore")

    rounds: int = Field(ge=0)
    user: DimensionScores
    ai: DimensionScores
    user_overall: float = Field(ge=0, le=10)
    ai_overall: float = Field(ge=0, le=10)
    note: str = ""


class DebateReport(BaseModel):
    """Structured final report produced by /conclude."""

    model_config = ConfigDict(extra="ignore")

    topic: str = Field(description="The debate topic.")
    initial_positions: PositionPair = Field(description="Positions at the start of the debate.")
    final_positions: PositionPair = Field(description="Positions at the end of the debate.")
    strongest_user_argument: str = Field(description="The user's single strongest argument across the debate.")
    strongest_ai_argument: str = Field(description="DIALECT's single strongest argument across the debate.")
    weakest_user_argument: str = Field(description="The user's weakest argument, and why.")
    weakest_ai_argument: str = Field(description="DIALECT's weakest argument, and why.")
    key_objections: list[str] = Field(default_factory=list)
    concessions: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    position_changes: list[str] = Field(default_factory=list)
    evaluation_summary: str = Field(description="Concise summary of the reasoning-quality evaluation.")
    user_score: int = Field(ge=0, le=10)
    ai_score: int = Field(ge=0, le=10)
    final_assessment: str = Field(description="Fair final assessment of the debate.")
    verdict: Verdict = Field(description="Who presented the stronger arguments, or a draw.")
