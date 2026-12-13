"""Enumerations and small shared value objects used across DIALECT."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class DebateMode(str, Enum):
    ADVERSARIAL = "adversarial"
    SOCRATIC = "socratic"
    STEELMAN = "steelman"
    DEVILS_ADVOCATE = "devils_advocate"
    FREE = "free"

    @property
    def label(self) -> str:
        return {
            DebateMode.ADVERSARIAL: "Adversarial",
            DebateMode.SOCRATIC: "Socratic",
            DebateMode.STEELMAN: "Steelman",
            DebateMode.DEVILS_ADVOCATE: "Devil's Advocate",
            DebateMode.FREE: "Free Debate",
        }[self]

    @property
    def description(self) -> str:
        return {
            DebateMode.ADVERSARIAL: "Actively challenge your position and press the weakest points.",
            DebateMode.SOCRATIC: "Expose assumptions through focused, uncomfortable questions.",
            DebateMode.STEELMAN: "Reconstruct your strongest case first, then challenge it.",
            DebateMode.DEVILS_ADVOCATE: "Defend the opposing view without asserting falsehoods as facts.",
            DebateMode.FREE: "A natural, unstructured intellectual conversation.",
        }[self]

    @classmethod
    def from_value(cls, value: str) -> "DebateMode":
        normalized = value.strip().lower().replace("'", "").replace(" ", "_")
        aliases = {
            "devil": cls.DEVILS_ADVOCATE,
            "devils": cls.DEVILS_ADVOCATE,
            "devil_advocate": cls.DEVILS_ADVOCATE,
            "devils_advocate": cls.DEVILS_ADVOCATE,
            "free_debate": cls.FREE,
        }
        if normalized in aliases:
            return aliases[normalized]
        return cls(normalized)


class DebateStatus(str, Enum):
    ACTIVE = "active"
    PAUSED = "paused"
    CONCLUDED = "concluded"


class Side(str, Enum):
    USER = "user"
    AI = "ai"


class Verdict(str, Enum):
    USER_STRONGER = "user_stronger"
    AI_STRONGER = "ai_stronger"
    COMPARABLE = "comparable"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"

    @property
    def label(self) -> str:
        return {
            Verdict.USER_STRONGER: "The user presented the stronger arguments.",
            Verdict.AI_STRONGER: "DIALECT presented the stronger arguments.",
            Verdict.COMPARABLE: "Both sides were comparably strong.",
            Verdict.INSUFFICIENT_EVIDENCE: "Insufficient evidence to determine a stronger side.",
        }[self]


class ConcessionRecord(BaseModel):
    """A single point conceded by one side."""

    model_config = ConfigDict(extra="ignore")

    side: Side = Field(default=Side.AI, description="Which side is conceding.")
    point: str = Field(description="The specific claim or sub-point being conceded.")
    reason: str = Field(description="Why the opposing argument defeats or weakens the point.")


class PositionPair(BaseModel):
    model_config = ConfigDict(extra="ignore")

    user: str = Field(description="The user's position.")
    ai: str = Field(description="DIALECT's position.")
