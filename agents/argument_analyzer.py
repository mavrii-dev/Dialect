"""Argument Analyzer agent."""

from __future__ import annotations

from core.llm import LLMClient
from prompts import debate_prompts as P
from schemas.debate import ArgumentAnalysis


class ArgumentAnalyzer:
    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def analyze(
        self,
        *,
        topic: str,
        central_question: str,
        user_position: str,
        ai_position: str,
        context: str,
        user_message: str,
    ) -> ArgumentAnalysis:
        return self.client.structured(
            "critic",
            ArgumentAnalysis,
            P.ARGUMENT_ANALYZER_SYSTEM,
            P.argument_analyzer_prompt(
                topic=topic,
                central_question=central_question,
                user_position=user_position,
                ai_position=ai_position,
                context=context,
                user_message=user_message,
            ),
        )
