"""Opponent agent: DIALECT's primary debating personality."""

from __future__ import annotations

from agents.base import to_json
from core.llm import LLMClient
from prompts import debate_prompts as P
from schemas.common import DebateMode
from schemas.debate import ArgumentAnalysis, Critique, OpponentPlan


class Opponent:
    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def plan(
        self,
        *,
        mode: DebateMode,
        context: str,
        analysis: ArgumentAnalysis,
        user_message: str,
    ) -> OpponentPlan:
        return self.client.structured(
            "debater",
            OpponentPlan,
            P.OPPONENT_SYSTEM,
            P.opponent_prompt(
                mode=mode,
                context=context,
                analysis_json=to_json(analysis),
                user_message=user_message,
            ),
        )

    def revise(
        self,
        *,
        mode: DebateMode,
        context: str,
        analysis: ArgumentAnalysis,
        previous_plan: OpponentPlan,
        critique: Critique,
        user_message: str,
    ) -> OpponentPlan:
        return self.client.structured(
            "debater",
            OpponentPlan,
            P.OPPONENT_REVISION_SYSTEM,
            P.opponent_revision_prompt(
                mode=mode,
                context=context,
                analysis_json=to_json(analysis),
                previous_plan_json=to_json(previous_plan),
                critique_json=to_json(critique),
                user_message=user_message,
            ),
        )
