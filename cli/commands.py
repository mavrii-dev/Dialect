"""Slash-command parsing and execution."""

from __future__ import annotations

from dataclasses import dataclass

from rich.prompt import Prompt

from cli.renderer import Renderer
from core.engine import DebateEngine
from core.exceptions import DialectError, InvalidCommandError
from schemas.common import DebateMode
from schemas.debate import DebateSession

COMMANDS: dict[str, str] = {
    "help": "Show available commands.",
    "exit": "Exit the current debate.",
    "conclude": "Generate the final debate report.",
    "score": "Show current argument evaluations.",
    "position": "Show both current positions.",
    "history": "Show previous debate rounds.",
    "mode": "Change debate mode.",
    "clear": "Clear the terminal display.",
    "save": "Save the current debate.",
    "quit": "Exit DIALECT.",
}


@dataclass
class ParsedCommand:
    name: str
    args: str = ""


def parse_command(text: str) -> ParsedCommand | None:
    """Return a command, None for an argument, or raise for unknown commands."""
    stripped = (text or "").strip()
    if not stripped.startswith("/"):
        return None
    body = stripped[1:].strip()
    if not body:
        raise InvalidCommandError(
            "Empty command.",
            hint="Type /help to see available commands.",
        )
    parts = body.split(maxsplit=1)
    name = parts[0].lower()
    args = parts[1].strip() if len(parts) > 1 else ""
    if name not in COMMANDS:
        raise InvalidCommandError(
            f"Unknown command '/{name}'.",
            hint="Type /help to see available commands. Commands are never sent as arguments.",
        )
    return ParsedCommand(name=name, args=args)


def select_mode(renderer: Renderer, current: DebateMode | None = None) -> DebateMode | None:
    renderer.mode_menu(current)
    modes = list(DebateMode)
    while True:
        raw = Prompt.ask(
            "Mode (number, name, or Enter to cancel)",
            default="",
            console=renderer.console,
            show_default=False,
        ).strip()
        if not raw:
            return None
        if raw.isdigit():
            index = int(raw)
            if 1 <= index <= len(modes):
                return modes[index - 1]
            renderer.warn(f"Choose a number between 1 and {len(modes)}.")
            continue
        try:
            return DebateMode.from_value(raw)
        except ValueError:
            renderer.warn(f"Unknown mode '{raw}'. Try a number or a mode name.")


def handle_command(
    command: ParsedCommand,
    engine: DebateEngine,
    renderer: Renderer,
    session: DebateSession,
) -> str:
    """Execute a command. Returns 'continue', 'exit', or 'quit'."""
    name = command.name
    try:
        if name == "help":
            renderer.help_table()
            return "continue"

        if name == "exit":
            engine.save(session)
            renderer.success("Debate saved. Returning to the main menu.")
            return "exit"

        if name == "quit":
            engine.save(session)
            renderer.success("Debate saved. Goodbye.")
            return "quit"

        if name == "conclude":
            with renderer.console.status("[magenta]Preparing the final report…[/magenta]"):
                report = engine.conclude(session)
            renderer.report_view(report)
            renderer.info("Debate concluded. Returning to the main menu.")
            return "exit"

        if name == "score":
            summary = engine.get_scores(session)
            renderer.score_view(summary, session)
            return "continue"

        if name == "position":
            state = engine.get_state(session)
            renderer.position_view(session, state, engine.concessions(session))
            return "continue"

        if name == "history":
            renderer.turns_view(engine.get_turns(session))
            return "continue"

        if name == "mode":
            chosen = select_mode(renderer, session.mode)
            if chosen is None:
                renderer.info("Mode unchanged.")
                return "continue"
            engine.set_mode(session, chosen)
            renderer.success(f"Debate mode changed to {chosen.label}.")
            renderer.debate_header(session)
            return "continue"

        if name == "clear":
            renderer.console.clear()
            renderer.debate_header(session)
            renderer.info("Screen cleared. Your next message continues the debate.")
            return "continue"

        if name == "save":
            engine.save(session)
            renderer.success(f"Saved at round {session.round:02d}.")
            return "continue"
    except DialectError as exc:
        renderer.error(str(exc), exc.hint)
        return "continue"

    renderer.warn(f"Command '/{name}' is not implemented.")
    return "continue"
