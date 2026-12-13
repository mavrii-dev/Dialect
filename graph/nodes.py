"""LangGraph node implementations.

Nodes are small adapters between typed state and the agent classes. No node
persists to SQLite: persistence is handled by the engine after a turn succeeds.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from agents.argument_analyzer import ArgumentAnalyzer
from agents.critic import Critic
from agents.judge import Judge
from agents.opponent import Opponent
from agents.response_generator import ResponseGenerator
from agents.summarizer import Summarizer
from agents.topic_analyzer import TopicAnalyzer
from config import Settings
from core.exceptions import DialectError
from core.llm import LLMClient, normalize_content
from core.logging_setup import get_logger
from graph.context import (
    build_context,
    build_report_evaluations,
    build_transcript_for_summary,
)
from graph.state import DebateState
from schemas.common import DebateMode, Side
from schemas.debate import (
    ArgumentAnalysis,
    Critique,
    OpponentPlan,
    PositionChange,
    TopicAnalysis,
    TurnRecord,
)
from schemas.evaluation import RoundEvaluation

logger = get_logger("nodes")

NODE_LABELS: dict[str, str] = {
    "topic_analyzer": "Framing the debate",
    "argument_analyzer": "Analyzing your argument",
    "summarize": "Condensing debate memory",
    "opponent": "Building counterarguments",
    "critic": "Stress-testing both sides",
    "opponent_revision": "Revising the response",
    "response_generator": "Writing DIALECT's reply",
    "judge": "Scoring the round",
}


def _require(schema: type[BaseModel], data: Any, label: str):
    if data is None:
        raise DialectError(f"Debate state is missing {label}; the turn cannot continue.")
    if isinstance(data, schema):
        return data
    try:
        return schema.model_validate(data)
    except Exception as exc:
        raise DialectError(f"Debate state contains an invalid {label}.") from exc


def _latest_human_text(state: DebateState) -> str:
    for message in reversed(state.get("messages", []) or []):
        if isinstance(message, HumanMessage):
            return normalize_content(message.content).strip()
    return (state.get("user_message") or "").strip()


def _mode(state: DebateState) -> DebateMode:
    try:
        return DebateMode.from_value(str(state.get("mode", "adversarial")))
    except ValueError:
        return DebateMode.ADVERSARIAL


def _concession_updates(
    state: DebateState,
    points: list[str],
    reason: str,
    round_number: int,
    side: Side = Side.AI,
) -> list[dict]:
    existing = {
        str(item.get("point", "")).strip().lower()
        for item in (state.get("concessions", []) or [])
    }
    records: list[dict] = []
    for point in points:
        cleaned = point.strip()
        if not cleaned or cleaned.lower() in existing:
            continue
        existing.add(cleaned.lower())
        records.append(
            {
                "side": side.value,
                "point": cleaned,
                "reason": reason.strip() or "Acknowledged as a valid point.",
                "round": round_number,
            }
        )
    return records


def _position_updates(state: DebateState, plan: OpponentPlan, round_number: int) -> dict:
    if not plan.position_changed or not plan.updated_position:
        return {}
    new_position = plan.updated_position.strip()
    current = str(state.get("ai_position", "")).strip()
    if not new_position or new_position == current:
        return {}
    return {
        "ai_position": new_position,
        "position_changes": [
            PositionChange(
                round=round_number,
                from_position=current,
                to_position=new_position,
                reason=plan.concession_reason or "The arguments warranted a revision.",
            ).model_dump(mode="json")
        ],
    }


class GraphNodes:
    def __init__(self, client: LLMClient, settings: Settings) -> None:
        self.client = client
        self.settings = settings
        self.topic = TopicAnalyzer(client)
        self.analyzer = ArgumentAnalyzer(client)
        self.opponent = Opponent(client)
        self.critic = Critic(client)
        self.judge = Judge(client)
        self.generator = ResponseGenerator()
        self.summarizer = Summarizer(client)

    # ------------------------------------------------------------------
    def topic_analyzer(self, state: DebateState) -> dict:
        round_number = int(state.get("round", 0) or 0) + 1
        updates: dict[str, Any] = {
            "round": round_number,
            "revisions_this_turn": 0,
            "needs_revision": False,
            "user_message": "",
            "analysis": None,
            "plan": None,
            "critique": None,
            "evaluation": None,
            "final_response": "",
        }

        analysis = state.get("topic_analysis")
        initial_ai = state.get("initial_ai_position")
        if not analysis:
            result = self.topic.analyze(
                str(state.get("topic", "")), str(state.get("user_position", ""))
            )
            updates["topic_analysis"] = result.model_dump(mode="json")
            updates["ai_position"] = result.ai_position
            if not initial_ai:
                updates["initial_ai_position"] = result.ai_position
            logger.info("round=%d topic analysed domain=%s", round_number, result.domain)
        elif not state.get("ai_position"):
            parsed = _require(TopicAnalysis, analysis, "topic analysis")
            updates["ai_position"] = parsed.ai_position
            if not initial_ai:
                updates["initial_ai_position"] = parsed.ai_position
        return updates

    # ------------------------------------------------------------------
    def argument_analyzer(self, state: DebateState) -> dict:
        user_message = _latest_human_text(state)
        if not user_message:
            raise DialectError("No user argument was found for this round.")

        topic_analysis = _require(
            TopicAnalysis, state.get("topic_analysis"), "topic analysis"
        )
        analysis = self.analyzer.analyze(
            topic=str(state.get("topic", "")),
            central_question=topic_analysis.central_question,
            user_position=str(state.get("user_position", "")),
            ai_position=str(state.get("ai_position", "")),
            context=build_context(state, self.settings.max_context_turns),
            user_message=user_message,
        )
        logger.info(
            "round=%s argument analysed fallacies=%d",
            state.get("round"),
            len(analysis.fallacies),
        )
        return {"analysis": analysis.model_dump(mode="json"), "user_message": user_message}

    # ------------------------------------------------------------------
    def summarize(self, state: DebateState) -> dict:
        messages = state.get("messages", []) or []
        upto = int(state.get("summarized_upto", 0) or 0)
        cut = max(0, len(messages) - self.settings.summary_keep_last)
        if cut <= upto:
            return {}

        segment = build_transcript_for_summary(state, upto, cut)
        previous = str(state.get("summary", "") or "")
        try:
            summary = self.summarizer.summarize(previous, segment)
            if not summary:
                raise DialectError("The summarizer returned an empty summary.")
        except DialectError as exc:
            logger.warning("summarisation failed, using heuristic fallback: %s", exc)
            summary = (
                f"{previous}\nEarlier debate (condensed): {segment[:700]}".strip()
            )
        logger.info("summarised messages %d..%d", upto, cut)
        return {"summary": summary, "summarized_upto": cut}

    # ------------------------------------------------------------------
    def opponent_node(self, state: DebateState) -> dict:
        analysis = _require(ArgumentAnalysis, state.get("analysis"), "argument analysis")
        round_number = int(state.get("round", 1) or 1)
        plan = self.opponent.plan(
            mode=_mode(state),
            context=build_context(state, self.settings.max_context_turns),
            analysis=analysis,
            user_message=str(state.get("user_message", "")),
        )
        updates: dict[str, Any] = {"plan": plan.model_dump(mode="json")}
        concessions = _concession_updates(
            state,
            plan.concessions,
            plan.concession_reason,
            round_number,
            Side.AI,
        )
        if concessions:
            updates["concessions"] = concessions
        updates.update(_position_updates(state, plan, round_number))
        return updates

    # ------------------------------------------------------------------
    def critic_node(self, state: DebateState) -> dict:
        analysis = _require(ArgumentAnalysis, state.get("analysis"), "argument analysis")
        plan = _require(OpponentPlan, state.get("plan"), "opponent plan")
        critique = self.critic.review(
            mode=_mode(state),
            context=build_context(state, self.settings.max_context_turns),
            user_message=str(state.get("user_message", "")),
            analysis=analysis,
            plan=plan,
        )
        logger.info(
            "round=%s critique strawman=%s revision=%s",
            state.get("round"),
            critique.strawman_risk,
            critique.needs_revision,
        )
        return {
            "critique": critique.model_dump(mode="json"),
            "needs_revision": bool(critique.needs_revision),
        }

    # ------------------------------------------------------------------
    def opponent_revision(self, state: DebateState) -> dict:
        analysis = _require(ArgumentAnalysis, state.get("analysis"), "argument analysis")
        plan = _require(OpponentPlan, state.get("plan"), "opponent plan")
        critique = _require(Critique, state.get("critique"), "critique")
        round_number = int(state.get("round", 1) or 1)
        revised = self.opponent.revise(
            mode=_mode(state),
            context=build_context(state, self.settings.max_context_turns),
            analysis=analysis,
            previous_plan=plan,
            critique=critique,
            user_message=str(state.get("user_message", "")),
        )
        updates: dict[str, Any] = {
            "plan": revised.model_dump(mode="json"),
            "revisions_this_turn": 1,
            "needs_revision": False,
        }
        concessions = _concession_updates(
            state,
            revised.concessions,
            revised.concession_reason,
            round_number,
            Side.AI,
        )
        if concessions:
            updates["concessions"] = concessions
        updates.update(_position_updates(state, revised, round_number))
        logger.info("round=%s opponent plan revised once", state.get("round"))
        return updates

    # ------------------------------------------------------------------
    def response_generator(self, state: DebateState) -> dict:
        analysis = _require(ArgumentAnalysis, state.get("analysis"), "argument analysis")
        plan = _require(OpponentPlan, state.get("plan"), "opponent plan")
        critique = _require(Critique, state.get("critique"), "critique")
        messages = self.generator.compose_messages(
            mode=_mode(state),
            context=build_context(state, self.settings.max_context_turns),
            analysis=analysis,
            plan=plan,
            critique=critique,
            user_message=str(state.get("user_message", "")),
        )
        text = self.client.invoke("debater", messages)
        text = self.generator.clean(text)
        if len(text) < 2:
            raise DialectError("The model produced an empty debate response.")
        return {"final_response": text, "messages": [AIMessage(content=text)]}

    # ------------------------------------------------------------------
    def judge_node(self, state: DebateState) -> dict:
        analysis = _require(ArgumentAnalysis, state.get("analysis"), "argument analysis")
        plan = _require(OpponentPlan, state.get("plan"), "opponent plan")
        critique = _require(Critique, state.get("critique"), "critique")
        response = str(state.get("final_response", ""))
        round_number = int(state.get("round", 1) or 1)

        evaluation: RoundEvaluation | None = None
        try:
            evaluation = self.judge.evaluate_round(
                round_number=round_number,
                context=build_context(state, self.settings.max_context_turns),
                user_message=str(state.get("user_message", "")),
                analysis=analysis,
                plan=plan,
                ai_response=response,
                critique=critique,
                prior_scores=build_report_evaluations(state),
            )
        except DialectError as exc:
            logger.warning("judge failed; round will be stored without scores: %s", exc)

        turn = TurnRecord(
            round=round_number,
            mode=_mode(state),
            user_message=str(state.get("user_message", "")),
            analysis=analysis,
            plan=plan,
            critique=critique,
            evaluation=evaluation,
            response=response,
        )

        updates: dict[str, Any] = {
            "turns": [turn.model_dump(mode="json")],
            "evaluation": evaluation.model_dump(mode="json") if evaluation else None,
        }
        if evaluation:
            updates["unresolved_questions"] = evaluation.unresolved_questions
            user_concessions = _concession_updates(
                state,
                evaluation.user_concessions,
                "The judge assessed that the user conceded this point.",
                round_number,
                Side.USER,
            )
            if user_concessions:
                updates["concessions"] = user_concessions
        return updates
