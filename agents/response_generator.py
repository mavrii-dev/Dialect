"""Response Generator agent.

The node invokes the chat model directly (instead of a helper) so LangGraph can
stream tokens to the CLI.
"""

from __future__ import annotations

import re

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from agents.base import to_json
from prompts import debate_prompts as P
from schemas.common import DebateMode
from schemas.debate import ArgumentAnalysis, Critique, OpponentPlan


class ResponseGenerator:
    def compose_messages(
        self,
        *,
        mode: DebateMode,
        context: str,
        analysis: ArgumentAnalysis,
        plan: OpponentPlan,
        critique: Critique,
        user_message: str,
    ) -> list[BaseMessage]:
        system = f"{P.RESPONSE_SYSTEM}\n\n{P.mode_block(mode)}"
        prompt = P.response_prompt(
            mode=mode,
            context=context,
            analysis_json=to_json(analysis),
            plan_json=to_json(plan),
            critique_json=to_json(critique),
            user_message=user_message,
        )
        return [SystemMessage(content=system), HumanMessage(content=prompt)]

    @staticmethod
    def clean(text: str) -> str:
        cleaned = text.strip()
        cleaned = re.sub(r"^(DIALECT|Assistant|AI)\s*[:\-]\s*", "", cleaned, flags=re.IGNORECASE)
        if cleaned.startswith("```") and cleaned.endswith("```"):
            cleaned = cleaned.strip("`").strip()
        return cleaned
