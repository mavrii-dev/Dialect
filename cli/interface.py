"""Interactive debate loop."""

from __future__ import annotations

import typer
from rich.text import Text

from cli.commands import handle_command, parse_command
from cli.menus import main_menu
from cli.renderer import Renderer
from config import get_settings
from core.auto_engine import AutoDebateRunner
from core.engine import DebateEngine
from core.exceptions import DialectError, InvalidCommandError
from core.llm import LLMClient
from core.logging_setup import setup_logging
from schemas.debate import DebateSession


def run_debate(engine: DebateEngine, renderer: Renderer, session: DebateSession) -> bool:
    """Run one debate. Returns False when the user asks to quit DIALECT."""
    renderer.debate_header(session)

    if session.round == 0 and session.opening_statement:
        renderer.opening(session.opening_statement)
    elif session.round > 0:
        messages = engine.repo.get_messages(session.id)
        last_ai = next(
            (m for m in reversed(messages) if m.role == "assistant" and m.round_number > 0),
            None,
        )
        if last_ai:
            renderer.assistant_message(last_ai.content, label=f"round {last_ai.round_number:02d}")
        renderer.info(f"Resumed at round {session.round:02d}. Your next message continues the debate.")

    renderer.console.print(
        Text("Type your argument. /help lists commands; /conclude ends the debate.", style="dim")
    )

    while True:
        try:
            line = renderer.console.input("[bold cyan]You ›[/] ")
        except (EOFError, KeyboardInterrupt):
            renderer.console.print()
            engine.save(session)
            renderer.info("Debate saved.")
            return True

        text = line.strip()
        if not text:
            continue

        try:
            command = parse_command(text)
        except InvalidCommandError as exc:
            renderer.error(str(exc), exc.hint)
            continue

        if command is not None:
            action = handle_command(command, engine, renderer, session)
            if action == "quit":
                return False
            if action == "exit":
                return True
            if session.status.value == "concluded":
                return True
            continue

        result = renderer.turn(
            engine,
            session,
            text,
            streaming=engine.settings.streaming,
        )
        if result is not None:
            renderer.console.print(
                Text(
                    f"Round {session.round:02d} · {session.mode.label} · "
                    f"{len(engine.get_turns(session))} completed",
                    style="dim",
                )
            )


def run_auto_cli(topic: str, rounds: int = 3) -> None:
    """Run one automatic AI-vs-AI debate directly from the command line."""
    settings = get_settings()
    renderer = Renderer()
    try:
        settings.require_api_key()
        settings.ensure_directories()
        setup_logging(settings)
        runner = AutoDebateRunner(LLMClient(settings))
        renderer.auto_debate_header(topic, rounds)
        with renderer.console.status("[magenta]The AI debate is starting…[/magenta]") as status:
            result = runner.run(
                topic,
                rounds=rounds,
                on_stage=lambda message: status.update(f"[magenta]{message}…[/magenta]"),
            )
        renderer.auto_debate_result(result)
    except DialectError as exc:
        renderer.error(str(exc), exc.hint)
        raise typer.Exit(code=1) from exc
    except Exception as exc:  # pragma: no cover - defensive
        renderer.error("The automatic debate failed.", str(exc)[:300])
        raise typer.Exit(code=1) from exc
    finally:
        renderer.console.print(Text("Ideas deserve a challenge.", style="italic dim"))


def run_interactive() -> None:
    settings = get_settings()
    renderer = Renderer()
    engine: DebateEngine | None = None
    try:
        engine = DebateEngine(settings)
        main_menu(engine, renderer)
    except KeyboardInterrupt:
        renderer.console.print()
        renderer.info("Interrupted. Completed turns are saved.")
    except DialectError as exc:
        renderer.error(str(exc), exc.hint)
    except Exception as exc:  # pragma: no cover - last-resort startup guard
        renderer.error("DIALECT could not start.", str(exc)[:300])
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass
        renderer.console.print(Text("Ideas deserve a challenge.", style="italic dim"))
