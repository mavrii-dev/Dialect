"""Automatic AI-versus-AI debate tests."""

from __future__ import annotations

import pytest

from cli.renderer import Renderer
from core.auto_engine import AutoDebateRunner, build_transcript
from core.exceptions import DialectError
from tests.conftest import FakeLLMClient, auto_speech


def test_auto_debate_generates_openings_rebuttals_and_closings():
    client = FakeLLMClient()
    result = AutoDebateRunner(client).run("Should rhino horn trade be legal?", rounds=2)

    assert result.rounds == 2
    assert len(result.speeches) == 6
    assert [speech.phase for speech in result.speeches] == [
        "opening",
        "opening",
        "rebuttal",
        "rebuttal",
        "closing",
        "closing",
    ]
    assert [speech.side for speech in result.speeches] == ["pro", "con"] * 3
    assert [speech.round for speech in result.speeches] == [1, 1, 2, 2, 2, 2]
    assert len(result.pro_speeches) == 3
    assert len(result.con_speeches) == 3
    assert result.verdict.winner == "pro"
    assert client.structured_calls.count("AutoSpeech") == 6
    assert client.structured_calls.count("AutoVerdict") == 1


def test_later_speeches_receive_the_prior_transcript():
    client = FakeLLMClient()
    AutoDebateRunner(client).run("Should rhino horn trade be legal?", rounds=2)

    speech_prompts = [prompt for name, prompt in client.prompts if name == "AutoSpeech"]
    con_opening = speech_prompts[1]
    assert "PRO · OPENING" in con_opening
    assert "Legal markets can outcompete poachers." in con_opening

    final_rebuttal = speech_prompts[3]
    assert "CON · OPENING" in final_rebuttal
    assert "TRANSCRIPT SO FAR" in final_rebuttal

    verdict_prompt = next(prompt for name, prompt in client.prompts if name == "AutoVerdict")
    assert "FULL TRANSCRIPT" in verdict_prompt
    assert "CLOSING" in verdict_prompt


def test_one_round_still_has_openings_and_closings():
    result = AutoDebateRunner(FakeLLMClient()).run("A topic worth debating", rounds=1)
    assert [speech.phase for speech in result.speeches] == [
        "opening",
        "opening",
        "closing",
        "closing",
    ]


def test_invalid_auto_debate_inputs_are_rejected():
    runner = AutoDebateRunner(FakeLLMClient())
    with pytest.raises(DialectError):
        runner.run("  ", rounds=2)
    with pytest.raises(DialectError):
        runner.run("Valid topic", rounds=0)
    with pytest.raises(DialectError):
        runner.run("Valid topic", rounds=6)


def test_empty_generated_speech_is_rejected():
    client = FakeLLMClient({type(auto_speech()): auto_speech(argument="")})
    with pytest.raises(DialectError):
        AutoDebateRunner(client).run("Valid topic", rounds=1)


def test_transcript_includes_evidence_and_concessions():
    speech = auto_speech(concession="Enforcement is genuinely difficult.")
    transcript = build_transcript([speech])
    assert "Evidence/mechanisms:" in transcript
    assert "Conceded: Enforcement is genuinely difficult." in transcript


def test_auto_debate_result_renders_winner_and_arguments():
    result = AutoDebateRunner(FakeLLMClient()).run("Should rhino horn trade be legal?", rounds=1)
    renderer = Renderer()
    renderer.console = renderer.console.__class__(record=True, width=110)

    renderer.auto_debate_header(result.topic, result.rounds)
    renderer.auto_debate_result(result)
    output = renderer.console.export_text()

    assert "PRO wins" in output
    assert "PRO 8/10" in output
    assert "CON 6/10" in output
    assert "Legal markets can outcompete poachers." in output
    assert "Why this side won" in output
