"""Judge agent: impartial scoring and final report."""

from __future__ import annotations

from agents.base import to_json
from core.llm import LLMClient
from prompts import debate_prompts as P
from schemas.debate import ArgumentAnalysis, Critique, OpponentPlan
from schemas.evaluation import DebateReport, RoundEvaluation


class Judge:
    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def evaluate_round(
        self,
        *,
        round_number: int,
        context: str,
        user_message: str,
        analysis: ArgumentAnalysis,
        plan: OpponentPlan,
        ai_response: str,
        critique: Critique,
        prior_scores: str,
    ) -> RoundEvaluation:
        return self.client.structured(
            "judge",
            RoundEvaluation,
            P.JUDGE_SYSTEM,
            P.judge_prompt(
                round_number=round_number,
                context=context,
                user_message=user_message,
                analysis_json=to_json(analysis),
                plan_json=to_json(plan),
                ai_response=ai_response,
                critique_json=to_json(critique),
                prior_scores=prior_scores,
            ),
        )

    def build_report(
        self,
        *,
        topic: str,
        initial_positions: str,
        final_positions: str,
        transcript: str,
        analyses: str,
        evaluations: str,
        concessions: str,
        position_changes: str,
        unresolved: str,
        aggregate_scores: str,
        rounds: int,
    ) -> DebateReport:
        return self.client.structured(
            "judge",
            DebateReport,
            P.REPORT_SYSTEM,
            P.report_prompt(
                topic=topic,
                initial_positions=initial_positions,
                final_positions=final_positions,
                transcript=transcript,
                analyses=analyses,
                evaluations=evaluations,
                concessions=concessions,
                position_changes=position_changes,
                unresolved=unresolved,
                aggregate_scores=aggregate_scores,
                rounds=rounds,
            ),
        )
