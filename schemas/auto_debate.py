"""Schemas for an automatic AI-versus-AI debate."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AutoSpeech(BaseModel):
    """One speech delivered by one side in an automatic debate."""

    model_config = ConfigDict(extra="ignore")

    side: Literal["pro", "con"] = Field(description="PRO supports the motion; CON opposes it.")
    phase: Literal["opening", "rebuttal", "closing"] = Field(description="Stage of the debate.")
    round: int = Field(ge=1, description="Debate round this speech belongs to.")
    headline: str = Field(description="A short, argumentative headline for the speech.")
    argument: str = Field(description="The spoken argument, around 120-220 words.")
    evidence: list[str] = Field(
        default_factory=list,
        description="Concrete examples, mechanisms, or evidence used. No fabricated citations.",
    )
    concession: str = Field(
        default="",
        description="A genuine point conceded to the other side, or an empty string.",
    )


class AutoVerdict(BaseModel):
    """Impartial decision at the end of an automatic debate."""

    model_config = ConfigDict(extra="ignore")

    winner: Literal["pro", "con", "draw"] = Field(description="Which side argued better.")
    pro_score: int = Field(ge=0, le=10, description="Reasoning-quality score for PRO.")
    con_score: int = Field(ge=0, le=10, description="Reasoning-quality score for CON.")
    rationale: str = Field(description="Two to four sentences explaining the decision.")
    decisive_factor: str = Field(description="The single factor that decided the debate.")
    strongest_pro: str = Field(description="PRO's strongest argument across the debate.")
    strongest_con: str = Field(description="CON's strongest argument across the debate.")
    key_clashes: list[str] = Field(
        default_factory=list,
        description="The main points of direct disagreement, stated neutrally.",
    )
