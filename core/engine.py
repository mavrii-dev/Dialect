"""High-level debate engine.

The engine is the seam between the CLI and the LangGraph workflow. It handles
debate creation, turn execution and streaming, persistence, resumption, mode
changes, scoring, and the final report.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage

from agents.judge import Judge
from agents.topic_analyzer import TopicAnalyzer
from config import Settings, get_settings
from core.exceptions import DebateNotFoundError, DialectError
from core.llm import LLMClient, normalize_content
from core.logging_setup import get_logger, setup_logging
from core.scoring import aggregate_rounds, fallback_report
from graph.context import (
    build_context,
    build_report_analyses,
    build_report_evaluations,
    build_report_transcript,
    dump_state,
    unresolved_questions,
)
from graph.nodes import NODE_LABELS
from graph.state import DebateState, empty_state
from graph.workflow import build_graph
from persistence.checkpoint import CheckpointStore
from persistence.history import DebateRecord, DebateRepository, ConcessionRow
from schemas.common import DebateMode, DebateStatus, PositionPair, Verdict
from schemas.debate import DebateSession, TopicAnalysis, TurnRecord
from schemas.evaluation import AggregateEvaluation, DebateReport, RoundEvaluation

logger = get_logger("engine")

TokenCallback = Callable[[str], None]
StatusCallback = Callable[[str], None]

# What the CLI shows after a node completes.
_NEXT_STATUS = {
    "topic_analyzer": "Analyzing your argument",
    "argument_analyzer": "Building counterarguments",
    "summarize": "Building counterarguments",
    "opponent": "Stress-testing both sides",
    "critic": "Writing DIALECT's reply",
    "opponent_revision": "Writing DIALECT's reply",
    "response_generator": "Scoring the round",
    "judge": "Finishing",
}


@dataclass
class TurnResult:
    round: int
    response: str
    mode: DebateMode
    evaluation: RoundEvaluation | None
    new_concessions: list[ConcessionRow] = field(default_factory=list)
    position_changed: bool = False
    streamed: bool = False


@dataclass
class ScoreSummary:
    aggregate: AggregateEvaluation
    latest: RoundEvaluation | None
    evaluations: list[RoundEvaluation]


class DebateEngine:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        repository: DebateRepository | None = None,
        client: LLMClient | None = None,
        checkpoint_store: CheckpointStore | None = None,
        graph: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        setup_logging(self.settings)
        self.repo = repository or DebateRepository(self.settings.db_path)
        self.client = client or LLMClient(self.settings)
        self.store = checkpoint_store or CheckpointStore.open(self.settings.ckpt_path)
        self.graph = graph or build_graph(self.client, self.settings, self.store.saver)
        self.judge = Judge(self.client)
        self._closed = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.store.close()
        finally:
            self.repo.close()

    def __enter__(self) -> "DebateEngine":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Debate creation / resumption
    # ------------------------------------------------------------------
    def create_debate(
        self,
        topic: str,
        user_position: str,
        mode: DebateMode | str = DebateMode.ADVERSARIAL,
    ) -> DebateSession:
        topic = (topic or "").strip()
        user_position = (user_position or "").strip()
        if len(topic) < 3:
            raise DialectError("Please enter a topic of at least 3 characters.")
        if len(user_position) < 3:
            raise DialectError("Please state your position in at least 3 characters.")
        debate_mode = mode if isinstance(mode, DebateMode) else DebateMode.from_value(str(mode))

        self.settings.require_api_key()
        analysis = TopicAnalyzer(self.client).analyze(topic, user_position)
        debate_id = uuid.uuid4().hex[:12]
        opening = analysis.opening_statement.strip()

        initial = self._build_initial_state(
            debate_id=debate_id,
            topic=topic,
            user_position=user_position,
            mode=debate_mode,
            analysis=analysis,
            opening=opening,
        )
        record = self.repo.create_debate(
            debate_id=debate_id,
            topic=topic,
            user_position=user_position,
            ai_position=analysis.ai_position,
            mode=debate_mode.value,
            opening_statement=opening,
            state=json.loads(dump_state(initial)),
        )
        logger.info("created debate %s mode=%s", debate_id, debate_mode.value)
        return self._session_from_record(record, opening)

    def resume(self, debate_id: str) -> DebateSession:
        record = self.repo.require_debate(debate_id)
        session = self._session_from_record(record)
        state = self._graph_state(session)
        if state:
            session.round = int(state.get("round", session.round) or session.round)
            session.ai_position = str(state.get("ai_position", session.ai_position))
            session.mode = DebateMode.from_value(str(state.get("mode", session.mode.value)))
        else:
            initial = self._initial_state_for_session(session)
            session.round = int(initial.get("round", session.round) or session.round)
        logger.info("resumed debate %s at round %d", debate_id, session.round)
        return session

    # ------------------------------------------------------------------
    # Turn execution
    # ------------------------------------------------------------------
    def turn(
        self,
        session: DebateSession,
        text: str,
        *,
        on_token: TokenCallback | None = None,
        on_status: StatusCallback | None = None,
    ) -> TurnResult:
        text = (text or "").strip()
        if not text:
            raise DialectError("Your argument cannot be empty.")
        record = self.repo.require_debate(session.id)
        if record.status == DebateStatus.CONCLUDED.value:
            raise DialectError(
                "This debate has been concluded. Start a new debate to continue arguing."
            )

        config = self._config(session.id)
        existing = self._graph_state(session)
        if existing:
            inputs: dict[str, Any] = {}
        else:
            inputs = dict(self._initial_state_for_session(session))
        inputs["messages"] = list(inputs.get("messages", []) or []) + [
            HumanMessage(content=text)
        ]

        self._emit_status(on_status, "Framing the debate")
        streamed = False
        streamed_text = ""
        try:
            for item in self.graph.stream(
                inputs,
                config=config,
                stream_mode=["messages", "updates"],
            ):
                if not isinstance(item, tuple) or len(item) != 2:
                    continue
                mode, data = item
                if mode == "messages":
                    chunk, metadata = data
                    node = (metadata or {}).get("langgraph_node")
                    if node == "response_generator":
                        piece = normalize_content(chunk.content)
                        if piece:
                            streamed = True
                            if piece == streamed_text:
                                # Some providers emit a final aggregate chunk; skip it.
                                continue
                            streamed_text += piece
                            if on_token:
                                on_token(piece)
                elif mode == "updates":
                    for node_name in data.keys():
                        label = _NEXT_STATUS.get(node_name)
                        if label:
                            self._emit_status(on_status, label)
        except KeyboardInterrupt:
            raise
        except DialectError:
            raise
        except Exception as exc:
            logger.exception("graph execution failed for debate %s", session.id)
            raise DialectError(
                "The debate turn could not be completed.",
                hint=str(exc)[:240] or "Check the log for details.",
            ) from exc

        state = self._graph_state(session)
        response = str(state.get("final_response", "") or "").strip()
        turns = state.get("turns", []) or []
        if not response or not turns:
            raise DialectError(
                "The debate turn produced no usable response.",
                hint="Please retry your argument.",
            )

        try:
            turn_record = TurnRecord.model_validate(turns[-1])
        except Exception as exc:
            raise DialectError("The debate turn produced an unreadable record.") from exc

        round_number = int(state.get("round", session.round + 1) or session.round + 1)
        new_concessions = self._persist_turn(
            session, state, turn_record, text, response, round_number
        )
        position_changed = bool(turn_record.plan.position_changed) or any(
            int(change.get("round", -1)) == round_number
            for change in state.get("position_changes", []) or []
        )
        self._sync_session(session, state)

        return TurnResult(
            round=round_number,
            response=response,
            mode=turn_record.mode,
            evaluation=turn_record.evaluation,
            new_concessions=new_concessions,
            position_changed=position_changed,
            streamed=streamed,
        )

    # ------------------------------------------------------------------
    # Mode / state
    # ------------------------------------------------------------------
    def set_mode(self, session: DebateSession, mode: DebateMode | str) -> DebateMode:
        debate_mode = mode if isinstance(mode, DebateMode) else DebateMode.from_value(str(mode))
        record = self.repo.require_debate(session.id)
        if record.status == DebateStatus.CONCLUDED.value:
            raise DialectError("Cannot change the mode of a concluded debate.")
        if self._graph_state(session):
            self.graph.update_state(self._config(session.id), {"mode": debate_mode.value})
        self.repo.update_debate(session.id, mode=debate_mode.value)
        session.mode = debate_mode
        logger.info("debate %s switched to %s", session.id, debate_mode.value)
        return debate_mode

    def save(self, session: DebateSession) -> None:
        state = self._graph_state(session)
        if not state:
            return
        self.repo.update_debate(
            session.id,
            state_json=dump_state(state),
            round_number=int(state.get("round", session.round) or session.round),
            ai_position=str(state.get("ai_position", session.ai_position)),
            summary=str(state.get("summary", "") or ""),
        )
        self._sync_session(session, state)

    def get_turns(self, session: DebateSession) -> list[TurnRecord]:
        state = self._graph_state(session)
        raw_turns = state.get("turns", []) or []
        if not raw_turns:
            # The checkpoint can be lost independently of the metadata database;
            # fall back to the latest state snapshot saved after the last turn.
            record = self.repo.require_debate(session.id)
            raw_turns = (record.state or {}).get("turns", []) or []
        turns: list[TurnRecord] = []
        for raw in raw_turns:
            try:
                turns.append(TurnRecord.model_validate(raw))
            except Exception:
                continue
        return turns

    def get_state(self, session: DebateSession) -> dict:
        state = self._graph_state(session)
        if state:
            return state
        return dict(self._initial_state_for_session(session))


    def concessions(self, session: DebateSession) -> list[ConcessionRow]:
        return self.repo.get_concessions(session.id)

    def get_scores(self, session: DebateSession) -> ScoreSummary:
        evaluations = self._evaluations(session)
        return ScoreSummary(
            aggregate=aggregate_rounds(evaluations),
            latest=evaluations[-1] if evaluations else None,
            evaluations=evaluations,
        )

    def get_report(self, session: DebateSession) -> DebateReport | None:
        raw = self.repo.get_report(session.id)
        if not raw:
            return None
        try:
            return DebateReport.model_validate(raw)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Conclusion
    # ------------------------------------------------------------------
    def conclude(self, session: DebateSession) -> DebateReport:
        existing = self.get_report(session)
        if existing and session.status == DebateStatus.CONCLUDED:
            return existing

        state = self._graph_state(session)
        if not state:
            state = dict(self._initial_state_for_session(session))
        turns = self.get_turns(session)
        evaluations = self._evaluations(session)
        aggregate = aggregate_rounds(evaluations)

        concession_rows = self.repo.get_concessions(session.id)
        concession_lines = [
            f"[{row.side}] {row.point} — {row.reason}" for row in concession_rows
        ]
        change_lines = [
            f"Round {change.get('round')}: {change.get('from_position')} → "
            f"{change.get('to_position')} ({change.get('reason')})"
            for change in state.get("position_changes", []) or []
        ]
        questions = unresolved_questions(state)

        positions = {
            "initial_user": session.user_position,
            "initial_ai": session.initial_ai_position,
            "final_ai": str(state.get("ai_position", session.ai_position)),
        }

        report: DebateReport
        if not turns:
            report = fallback_report(
                topic=session.topic,
                user_position=positions["initial_user"],
                initial_ai_position=positions["initial_ai"],
                final_ai_position=positions["final_ai"],
                session_state=state,
                evaluations=evaluations,
                concession_lines=concession_lines,
                position_change_lines=change_lines,
                note="No completed rounds were available, so no model judgement was requested.",
            )
        else:
            initial_positions = (
                f"User: {positions['initial_user']}\nDIALECT: {positions['initial_ai']}"
            )
            final_positions = (
                f"User: {positions['initial_user']}\nDIALECT: {positions['final_ai']}"
            )
            aggregate_text = (
                f"User {aggregate.user_overall}/10, DIALECT {aggregate.ai_overall}/10 "
                f"across {aggregate.rounds} judged round(s). {aggregate.note}"
            )
            try:
                report = self.judge.build_report(
                    topic=session.topic,
                    initial_positions=initial_positions,
                    final_positions=final_positions,
                    transcript=build_report_transcript(state),
                    analyses=build_report_analyses(state),
                    evaluations=build_report_evaluations(state),
                    concessions="\n".join(concession_lines) or "(none)",
                    position_changes="\n".join(change_lines) or "(none)",
                    unresolved="\n".join(questions) or "(none)",
                    aggregate_scores=aggregate_text,
                    rounds=len(turns),
                )
                report.initial_positions = PositionPair(
                    user=positions["initial_user"], ai=positions["initial_ai"]
                )
                report.final_positions = PositionPair(
                    user=positions["initial_user"], ai=positions["final_ai"]
                )
                if aggregate.rounds:
                    report.user_score = int(round(aggregate.user_overall))
                    report.ai_score = int(round(aggregate.ai_overall))
                else:
                    report.verdict = Verdict.INSUFFICIENT_EVIDENCE
                if concession_lines:
                    report.concessions = concession_lines
            except DialectError as exc:
                logger.warning("report generation failed, using fallback: %s", exc)
                report = fallback_report(
                    topic=session.topic,
                    user_position=positions["initial_user"],
                    initial_ai_position=positions["initial_ai"],
                    final_ai_position=positions["final_ai"],
                    session_state=state,
                    evaluations=evaluations,
                    concession_lines=concession_lines,
                    position_change_lines=change_lines,
                    note="Generated locally because the judge model was unavailable.",
                )

        self.repo.save_report(session.id, report.model_dump(mode="json"))
        self.repo.update_debate(
            session.id,
            status=DebateStatus.CONCLUDED.value,
            state_json=dump_state(state),
            round_number=int(state.get("round", session.round) or session.round),
            ai_position=positions["final_ai"],
            summary=str(state.get("summary", "") or ""),
        )
        session.status = DebateStatus.CONCLUDED
        session.ai_position = positions["final_ai"]
        logger.info("concluded debate %s verdict=%s", session.id, report.verdict.value)
        return report

    def history(self, limit: int = 50) -> list[DebateRecord]:
        return self.repo.list_debates(limit=limit)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _config(self, debate_id: str) -> dict:
        return {
            "configurable": {"thread_id": debate_id},
            "recursion_limit": 40,
        }

    def _graph_state(self, session: DebateSession) -> dict:
        snapshot = self.graph.get_state(self._config(session.id))
        return dict(snapshot.values or {})

    @staticmethod
    def _emit_status(callback: StatusCallback | None, label: str) -> None:
        if callback:
            callback(label)

    def _build_initial_state(
        self,
        *,
        debate_id: str,
        topic: str,
        user_position: str,
        mode: DebateMode,
        analysis: TopicAnalysis,
        opening: str,
    ) -> DebateState:
        state = empty_state()
        state.update(
            {
                "debate_id": debate_id,
                "topic": topic,
                "user_position": user_position,
                "ai_position": analysis.ai_position,
                "initial_ai_position": analysis.ai_position,
                "mode": mode.value,
                "topic_analysis": analysis.model_dump(mode="json"),
                "messages": [AIMessage(content=opening)] if opening else [],
            }
        )
        return state

    def _initial_state_for_session(self, session: DebateSession) -> DebateState:
        record = self.repo.require_debate(session.id)
        state = empty_state()
        for key, value in (record.state or {}).items():
            if key in state and key != "messages":
                state[key] = value  # type: ignore[literal-required]
        state.update(
            {
                "debate_id": record.id,
                "topic": record.topic,
                "user_position": record.user_position,
                "ai_position": record.ai_position,
                "initial_ai_position": (record.state or {}).get(
                    "initial_ai_position", record.ai_position
                ),
                "mode": record.mode,
                "round": record.round_number,
            }
        )
        messages: list[Any] = []
        opening = session.opening_statement
        if opening:
            messages.append(AIMessage(content=opening))
        for row in self.repo.get_messages(record.id):
            if row.role == "assistant" and row.round_number == 0:
                continue
            if row.role == "user":
                messages.append(HumanMessage(content=row.content))
            elif row.role == "assistant":
                messages.append(AIMessage(content=row.content))
        state["messages"] = messages
        return state

    def _session_from_record(
        self, record: DebateRecord, opening: str | None = None
    ) -> DebateSession:
        if opening is None:
            opening = ""
            for row in self.repo.get_messages(record.id):
                if row.role == "assistant" and row.round_number == 0:
                    opening = row.content
                    break
        try:
            status = DebateStatus(record.status)
        except ValueError:
            status = DebateStatus.PAUSED
        initial_ai = (record.state or {}).get("initial_ai_position", record.ai_position)
        return DebateSession(
            id=record.id,
            topic=record.topic,
            user_position=record.user_position,
            ai_position=record.ai_position,
            initial_ai_position=initial_ai,
            mode=DebateMode.from_value(record.mode),
            status=status,
            round=record.round_number,
            opening_statement=opening,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )

    def _persist_turn(
        self,
        session: DebateSession,
        state: dict,
        turn: TurnRecord,
        user_text: str,
        response: str,
        round_number: int,
    ) -> list[ConcessionRow]:
        self.repo.add_message(session.id, "user", user_text, round_number)
        self.repo.add_message(session.id, "assistant", response, round_number)
        if turn.evaluation:
            self.repo.add_evaluation(
                session.id, turn.evaluation.model_dump(mode="json"), round_number
            )

        existing = {
            (row.side, row.point.strip().lower())
            for row in self.repo.get_concessions(session.id)
        }
        for item in state.get("concessions", []) or []:
            if int(item.get("round", 0) or 0) != round_number:
                continue
            key = (str(item.get("side", "ai")), str(item.get("point", "")).strip().lower())
            if key in existing or not key[1]:
                continue
            existing.add(key)
            self.repo.add_concession(
                session.id,
                key[0],
                str(item.get("point", "")),
                str(item.get("reason", "")),
                round_number,
            )

        self.repo.update_debate(
            session.id,
            ai_position=str(state.get("ai_position", session.ai_position)),
            round_number=round_number,
            summary=str(state.get("summary", "") or ""),
            state_json=dump_state(state),
            status=DebateStatus.ACTIVE.value,
        )
        return [row for row in self.repo.get_concessions(session.id) if row.round_number == round_number]

    def _sync_session(self, session: DebateSession, state: dict) -> None:
        session.round = int(state.get("round", session.round) or session.round)
        session.ai_position = str(state.get("ai_position", session.ai_position))
        session.mode = DebateMode.from_value(str(state.get("mode", session.mode.value)))
        record = self.repo.get_debate(session.id)
        if record:
            session.status = DebateStatus(record.status)
            session.updated_at = record.updated_at

    def _evaluations(self, session: DebateSession) -> list[RoundEvaluation]:
        evaluations: list[RoundEvaluation] = []
        seen_rounds: set[int] = set()
        for record in self.repo.get_evaluations(session.id):
            if record.data.get("kind") == "final_report":
                continue
            try:
                evaluation = RoundEvaluation.model_validate(record.data)
            except Exception:
                continue
            if evaluation.round in seen_rounds:
                continue
            seen_rounds.add(evaluation.round)
            evaluations.append(evaluation)
        if evaluations:
            return evaluations

        # Fallback to checkpointed turns if the evaluation table was lost.
        for turn in self.get_turns(session):
            if turn.evaluation and turn.evaluation.round not in seen_rounds:
                seen_rounds.add(turn.evaluation.round)
                evaluations.append(turn.evaluation)
        return evaluations
