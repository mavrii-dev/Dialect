"""Renderer tests for final streamed/non-streamed output."""

from __future__ import annotations

from types import SimpleNamespace

from rich.console import Console

from cli.renderer import Renderer
from core.engine import TurnResult
from schemas.common import DebateMode


class _FakeEngine:
    def __init__(self, *, stream: bool) -> None:
        self.stream = stream
        self.settings = SimpleNamespace(streaming=stream)

    def turn(self, session, text, *, on_token=None, on_status=None):
        if on_status:
            on_status("Writing DIALECT's reply")
        if on_token:
            on_token("Final ")
            on_token("response.")
        return TurnResult(
            round=1,
            response="Final response.",
            mode=DebateMode.ADVERSARIAL,
            evaluation=None,
            new_concessions=[],
            position_changed=False,
            streamed=self.stream,
        )


def test_final_panel_is_rendered_with_streaming(engine):
    session = engine.create_debate("Topic", "A position.")
    renderer = Renderer()
    renderer.console = Console(record=True, width=100)

    result = renderer.turn(_FakeEngine(stream=True), session, "An argument.", streaming=True)

    assert result is not None
    assert "Final response." in renderer.console.export_text()


def test_final_panel_is_rendered_without_streaming(engine):
    session = engine.create_debate("Topic", "A position.")
    renderer = Renderer()
    renderer.console = Console(record=True, width=100)

    result = renderer.turn(_FakeEngine(stream=False), session, "An argument.", streaming=False)

    assert result is not None
    assert "Final response." in renderer.console.export_text()
