"""Independent Critic agent."""

from __future__ import annotations

from agents.base import to_json
from core.llm import LLMClient
from prompts import debate_prompts as P
from schemas.common import DebateMode
from schemas.debate import ArgumentAnalysis, Critique, OpponentPlan


class Critic:
    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def review(
        self,
        *,
        mode: DebateMode,
        context: str,
        user_message: str,
        analysis: ArgumentAnalysis,
        plan: OpponentPlan,
    ) -> Critique:
        return self.client.structured(
            "critic",
            Critique,
            P.CRITIC_SYSTEM,
            P.critic_prompt(
                mode=mode,
                context=context,
                user_message=user_message,
                analysis_json=to_json(analysis),
                plan_json=to_json(plan),
            ),
        )
