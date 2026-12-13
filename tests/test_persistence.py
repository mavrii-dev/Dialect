"""SQLite persistence, resumption, and report storage tests."""

from __future__ import annotations

import sqlite3

import pytest

from core.engine import DebateEngine
from core.exceptions import DebateNotFoundError, DialectError
from schemas.common import DebateStatus
from tests.conftest import FakeLLMClient


def test_repository_tables_are_created(settings):
    engine = DebateEngine(settings, client=FakeLLMClient())
    try:
        conn = sqlite3.connect(settings.db_path)
        names = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        conn.close()
        assert {"debates", "messages", "evaluations", "concessions"} <= names
    finally:
        engine.close()


def test_debate_metadata_messages_and_scores_persist(engine):
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    engine.turn(session, "Legal sales would fund rangers.")

    record = engine.repo.require_debate(session.id)
    assert record.topic == "Rhino trade"
    assert record.round_number == 1
    assert record.status == "active"

    messages = engine.repo.get_messages(session.id)
    assert [m.role for m in messages] == ["assistant", "user", "assistant"]
    assert messages[0].round_number == 0
    assert messages[1].content == "Legal sales would fund rangers."

    evaluations = engine.repo.get_evaluations(session.id)
    assert len(evaluations) == 1
    assert evaluations[0].data["user"]["overall"] == 7

    concessions = engine.repo.get_concessions(session.id)
    assert len(concessions) == 1
    assert concessions[0].side == "ai"


def test_resume_after_restart_keeps_context(settings):
    client = FakeLLMClient()
    engine = DebateEngine(settings, client=client)
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    engine.turn(session, "Legal sales would fund rangers.")
    engine.turn(session, "Bans have failed for decades.")
    debate_id = session.id
    engine.close()

    client2 = FakeLLMClient()
    engine2 = DebateEngine(settings, client=client2)
    try:
        resumed = engine2.resume(debate_id)
        assert resumed.id == debate_id
        assert resumed.round == 2
        assert resumed.status == DebateStatus.ACTIVE
        assert len(engine2.get_turns(resumed)) == 2

        result = engine2.turn(resumed, "Demand reduction is more effective.")
        assert result.round == 3
        assert len(engine2.get_turns(resumed)) == 3
        assert len(engine2.repo.get_messages(debate_id)) == 7
    finally:
        engine2.close()


def test_resume_when_checkpoint_is_missing_uses_sqlite_history(settings):
    client = FakeLLMClient()
    engine = DebateEngine(settings, client=client)
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    result = engine.turn(session, "Legal sales would fund rangers.")
    engine.close()

    # Simulate a lost checkpoint database while SQLite metadata survives.
    settings.ckpt_path.unlink(missing_ok=True)

    engine2 = DebateEngine(settings, client=FakeLLMClient())
    try:
        resumed = engine2.resume(session.id)
        assert resumed.round == 1
        assert len(engine2.get_turns(resumed)) == 1
        result2 = engine2.turn(resumed, "Enforcement costs matter.")
        assert result2.round == 2
        assert result2.response
        assert len(engine2.get_turns(resumed)) == 2
    finally:
        engine2.close()


def test_conclusion_is_saved_and_resumable(settings):
    engine = DebateEngine(settings, client=FakeLLMClient())
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    engine.turn(session, "Legal sales would fund rangers.")
    report = engine.conclude(session)
    assert report.verdict is not None

    record = engine.repo.require_debate(session.id)
    assert record.status == "concluded"
    assert record.report is not None

    engine.close()
    engine2 = DebateEngine(settings, client=FakeLLMClient())
    try:
        resumed = engine2.resume(session.id)
        assert resumed.status == DebateStatus.CONCLUDED
        saved = engine2.get_report(resumed)
        assert saved is not None
        assert saved.topic == "Rhino trade"
        with pytest.raises(DialectError):
            engine2.turn(resumed, "One more point.")
    finally:
        engine2.close()


def test_missing_debate_raises(engine):
    with pytest.raises(DebateNotFoundError):
        engine.resume("does-not-exist")


def test_list_debates_orders_by_update(engine):
    first = engine.create_debate("First topic", "First position here.")
    second = engine.create_debate("Second topic", "Second position here.")
    engine.turn(second, "A newer argument.")
    records = engine.history()
    assert records[0].id == second.id
    assert {record.id for record in records} == {first.id, second.id}
