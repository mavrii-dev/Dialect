"""Command parsing and invalid-input tests."""

from __future__ import annotations

import pytest

from cli.commands import parse_command
from config import Settings
from core.engine import DebateEngine
from core.exceptions import ConfigurationError, DialectError, InvalidCommandError
from tests.conftest import FakeLLMClient


def test_plain_text_is_an_argument_not_a_command():
    assert parse_command("Legal trade could work.") is None
    assert parse_command("  /help me please") is not None


def test_known_commands_and_arguments_are_parsed():
    command = parse_command("/mode socratic")
    assert command is not None
    assert command.name == "mode"
    assert command.args == "socratic"

    command = parse_command("/HELP")
    assert command is not None
    assert command.name == "help"
    assert command.args == ""


def test_unknown_and_empty_commands_raise():
    with pytest.raises(InvalidCommandError):
        parse_command("/nonsense")
    with pytest.raises(InvalidCommandError):
        parse_command("/")


def test_empty_topic_or_position_is_rejected(engine):
    with pytest.raises(DialectError):
        engine.create_debate("  ", "A position")
    with pytest.raises(DialectError):
        engine.create_debate("A topic", "  ")


def test_empty_argument_is_rejected(engine):
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    with pytest.raises(DialectError):
        engine.turn(session, "   ")


def test_missing_api_key_is_reported(settings):
    no_key = Settings(
        groq_api_key=None,
        data_dir=settings.data_dir,
        database_path=settings.database_path,
        checkpoint_path=settings.checkpoint_path,
        log_path=settings.log_path,
    )
    engine = DebateEngine(no_key, client=FakeLLMClient())
    try:
        with pytest.raises(ConfigurationError):
            engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    finally:
        engine.close()


def test_topic_analysis_failure_is_surfaced(settings):
    client = FakeLLMClient()
    client.errors["TopicAnalysis"] = DialectError("topic model failed")
    engine = DebateEngine(settings, client=client)
    try:
        with pytest.raises(DialectError):
            engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    finally:
        engine.close()


def test_response_failure_does_not_persist_a_half_turn(engine, fake_client):
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    fake_client.errors["response_generator"] = DialectError("response model failed")

    with pytest.raises(DialectError):
        engine.turn(session, "Legal sales would fund rangers.")

    assert len(engine.repo.get_messages(session.id)) == 1  # opening only
    assert engine.repo.require_debate(session.id).round_number == 0


def test_switching_mode_after_conclusion_is_rejected(engine):
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    engine.turn(session, "Legal sales would fund rangers.")
    engine.conclude(session)
    with pytest.raises(DialectError):
        engine.set_mode(session, "socratic")
