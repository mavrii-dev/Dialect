"""Conversation summarizer used to keep long debates inside the context window."""

from __future__ import annotations

from core.llm import LLMClient
from prompts import debate_prompts as P


class Summarizer:
    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def summarize(self, previous_summary: str, transcript: str) -> str:
        return self.client.text(
            "judge",
            P.SUMMARIZER_SYSTEM,
            P.summarizer_prompt(previous_summary, transcript),
        ).strip()
