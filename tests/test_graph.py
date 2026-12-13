"""Graph execution and workflow tests (no network)."""

from __future__ import annotations

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from config import Settings
from core.engine import DebateEngine
from schemas.common import DebateMode
from tests.conftest import FakeLLMClient, critique


def _prompt(client: FakeLLMClient, name: str) -> str:
    matching = [prompt for schema, prompt in client.prompts if schema == name]
    assert matching, f"no prompt captured for {name}"
    return matching[-1]


def test_new_debate_and_first_turn(engine, fake_client):
    session = engine.create_debate(
        "Rhino conservation ethics",
        "Legal trade could fund conservation.",
        DebateMode.ADVERSARIAL,
    )
    assert session.round == 0
    assert session.opening_statement
    assert "legalis" in session.ai_position.lower()

    result = engine.turn(session, "Legal sales would capture poaching revenue.")

    assert result.round == 1
    assert result.response
    assert result.evaluation is not None
    assert result.evaluation.user.overall == 7
    assert session.round == 1
    assert len(engine.get_turns(session)) == 1
    assert len(engine.repo.get_messages(session.id)) == 3  # opening + user + assistant
    state = engine.get_state(session)
    assert len(state["messages"]) == 3
    assert state["turns"][0]["round"] == 1


def test_multiple_turns_include_recent_history_in_context(engine, fake_client):
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    engine.turn(session, "Legal sales would fund rangers.")
    engine.turn(session, "Bans have failed for decades.")

    assert len(engine.get_turns(session)) == 2
    prompt = _prompt(fake_client, "ArgumentAnalysis")
    assert "Round 1" in prompt
    assert "Legal sales would fund rangers" in prompt
    assert len(engine.repo.get_messages(session.id)) == 5


def test_critic_can_trigger_single_revision(engine, fake_client):
    fake_client.responses[type(critique())] = critique(
        needs_revision=True,
        revision_instructions="Remove the strawman and answer the strongest objection.",
        strawman_risk="medium",
    )
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    engine.turn(session, "Regulation can channel revenue.")

    assert fake_client.structured_calls.count("OpponentPlan") == 2
    state = engine.get_state(session)
    assert state["revisions_this_turn"] == 1
    assert state["needs_revision"] is False


def test_summarization_runs_when_context_grows(engine, fake_client):
    engine.settings.summary_trigger_messages = 4
    engine.settings.summary_keep_last = 2
    fake_client.text_response = "Earlier rounds: funding claim versus demand expansion."
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    for message in ["One funding point.", "Two enforcement point.", "Three demand point."]:
        engine.turn(session, message)

    state = engine.get_state(session)
    assert state["summary"].startswith("Earlier rounds")
    assert state["summarized_upto"] > 0
    assert fake_client.text_calls  # summarizer was called


def test_mode_switch_before_first_turn_is_used(engine, fake_client):
    session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
    engine.set_mode(session, DebateMode.SOCRATIC)
    engine.turn(session, "Legal sales would fund rangers.")

    assert session.mode == DebateMode.SOCRATIC
    state = engine.get_state(session)
    assert state["mode"] == "socratic"
    opponent_prompt = _prompt(fake_client, "OpponentPlan")
    assert "SOCRATIC" in opponent_prompt


def test_streaming_tokens_are_forwarded_once(settings):
    class StreamingFake(FakeLLMClient):
        def invoke(self, role, messages):
            return FakeListChatModel(responses=[self.invoke_text]).invoke(messages).content

    client = StreamingFake()
    engine = DebateEngine(settings, client=client)
    try:
        session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
        tokens: list[str] = []
        result = engine.turn(session, "Legal sales would fund rangers.", on_token=tokens.append)
        assert result.streamed is True
        assert "".join(tokens) == result.response
    finally:
        engine.close()


def test_graph_state_is_checkpointed(settings, fake_client):
    engine = DebateEngine(settings, client=fake_client)
    try:
        session = engine.create_debate("Rhino trade", "Legal trade could fund conservation.")
        engine.turn(session, "First argument.")
        config = engine._config(session.id)
        history = list(engine.graph.get_state_history(config))
        assert len(history) >= 2  # initial + at least one super-step
    finally:
        engine.close()
