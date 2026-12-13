"""Topic Analyzer agent."""

from __future__ import annotations

from core.llm import LLMClient
from prompts import debate_prompts as P
from schemas.debate import TopicAnalysis


class TopicAnalyzer:
    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def analyze(self, topic: str, user_position: str) -> TopicAnalysis:
        return self.client.structured(
            "debater",
            TopicAnalysis,
            P.TOPIC_ANALYZER_SYSTEM,
            P.topic_analyzer_prompt(topic, user_position),
        )
