"""Interactive menus for the DIALECT CLI."""

from __future__ import annotations

import getpass
import os

from dotenv import set_key
from rich.prompt import Prompt

from cli.commands import select_mode
from cli.renderer import Renderer
from config import PROJECT_ROOT
from core.auto_engine import AutoDebateRunner
from core.engine import DebateEngine
from core.exceptions import DialectError
from schemas.common import DebateMode, DebateStatus

ENV_PATH = PROJECT_ROOT / ".env"


def _persist(key: str, value: str) -> None:
    ENV_PATH.touch(exist_ok=True)
    set_key(str(ENV_PATH), key, value)
    os.environ[key] = value


def _ask(renderer: Renderer, prompt: str, default: str = "") -> str:
    return Prompt.ask(
        prompt,
        default=default,
        console=renderer.console,
        show_default=bool(default),
    ).strip()


def _open_debate(engine: DebateEngine, renderer: Renderer, session) -> bool:
    from cli.interface import run_debate

    return run_debate(engine, renderer, session)


def run_auto_debate(engine: DebateEngine, renderer: Renderer) -> bool:
    renderer.rule()
    topic = _ask(renderer, "Topic for the AI debate")
    if not topic:
        renderer.info("Cancelled. A topic is required.")
        return True
    if topic.lower() in {"cancel", "back"}:
        return True

    raw_rounds = _ask(renderer, "Rounds (1-5)", default="3")
    try:
        rounds = int(raw_rounds)
        if not 1 <= rounds <= 5:
            raise ValueError
    except ValueError:
        renderer.warn("Rounds must be a number between 1 and 5.")
        return True

    try:
        engine.settings.require_api_key()
    except DialectError as exc:
        renderer.error(str(exc), exc.hint)
        return True

    runner = AutoDebateRunner(engine.client)
    renderer.auto_debate_header(topic, rounds)
    try:
        with renderer.console.status("[magenta]The AI debate is starting…[/magenta]") as status:
            result = runner.run(
                topic,
                rounds=rounds,
                on_stage=lambda message: status.update(f"[magenta]{message}…[/magenta]"),
            )
    except DialectError as exc:
        renderer.error(str(exc), exc.hint)
        return True
    except Exception as exc:  # pragma: no cover - defensive
        renderer.error("The automatic debate failed.", str(exc)[:240])
        return True

    renderer.auto_debate_result(result)
    renderer.rule()
    renderer.info("Press Enter to return to the main menu.")
    try:
        renderer.console.input("")
    except (EOFError, KeyboardInterrupt):
        pass
    return True


def start_new_debate(engine: DebateEngine, renderer: Renderer) -> bool:
    renderer.rule()
    topic = _ask(renderer, "Topic")
    if not topic:
        renderer.info("Cancelled. A topic is required.")
        return True
    if topic.lower() in {"cancel", "back"}:
        return True
    position = _ask(renderer, "Your position")
    if not position:
        renderer.info("Cancelled. A position is required.")
        return True
    if position.lower() in {"cancel", "back"}:
        return True

    mode = select_mode(renderer)
    if mode is None:
        mode = DebateMode.ADVERSARIAL
        renderer.info("No mode selected; using Adversarial.")

    try:
        with renderer.console.status("[magenta]Preparing the debate…[/magenta]"):
            session = engine.create_debate(topic, position, mode)
    except DialectError as exc:
        renderer.error(str(exc), exc.hint)
        return True
    except Exception as exc:  # pragma: no cover - defensive
        renderer.error("Could not create the debate.", str(exc)[:240])
        return True

    renderer.success(f"Debate created · {session.short_id}")
    return _open_debate(engine, renderer, session)


def _resolve(records, raw: str):
    prefix = raw.strip().lstrip("#").lower()
    if not prefix:
        return None, []
    exact = [record for record in records if record.id.lower() == prefix]
    if exact:
        return exact[0], exact
    matches = [record for record in records if record.id.lower().startswith(prefix)]
    return (matches[0] if len(matches) == 1 else None), matches


def resume_debate(engine: DebateEngine, renderer: Renderer) -> bool:
    renderer.rule()
    records = engine.history(50)
    renderer.history_table(records)
    if not records:
        return True

    raw = _ask(renderer, "Debate id (prefix ok, blank to cancel)")
    if not raw:
        return True
    record, matches = _resolve(records, raw)
    if record is None:
        if matches:
            renderer.warn("That prefix matches multiple debates. Be more specific.")
        else:
            renderer.warn("No saved debate matches that id.")
        return True

    try:
        session = engine.resume(record.id)
    except DialectError as exc:
        renderer.error(str(exc), exc.hint)
        return True

    if session.status == DebateStatus.CONCLUDED:
        renderer.history_detail(
            record,
            engine.repo.get_messages(record.id),
            engine.repo.get_report(record.id),
        )
        renderer.info("This debate is concluded; it is shown read-only.")
        return True

    renderer.success(f"Resumed · {session.short_id}")
    return _open_debate(engine, renderer, session)


def debate_history(engine: DebateEngine, renderer: Renderer) -> bool:
    renderer.rule()
    records = engine.history(50)
    renderer.history_table(records)
    if not records:
        return True

    raw = _ask(renderer, "Debate id to inspect (prefix ok, blank to return)")
    if not raw:
        return True
    record, matches = _resolve(records, raw)
    if record is None:
        if matches:
            renderer.warn("That prefix matches multiple debates. Be more specific.")
        else:
            renderer.warn("No saved debate matches that id.")
        return True

    renderer.history_detail(
        record,
        engine.repo.get_messages(record.id),
        engine.repo.get_report(record.id),
    )
    renderer.info("Press Enter to return to the menu.")
    try:
        renderer.console.input("")
    except (EOFError, KeyboardInterrupt):
        pass
    return True


def settings_menu(engine: DebateEngine, renderer: Renderer) -> bool:
    settings = engine.settings
    while True:
        renderer.rule()
        renderer.settings_view(settings)
        table_help = (
            "[1] Set Groq API key   [2] Change model   [3] Change temperature\n"
            "[4] Toggle streaming   [5] Back"
        )
        renderer.console.print(table_help, style="dim")
        choice = _ask(renderer, "Setting", default="5")
        if choice in {"5", "back", "b", ""}:
            return True

        if choice == "1":
            key = getpass.getpass("New GROQ_API_KEY (blank cancels): ").strip()
            if not key:
                renderer.info("Cancelled.")
                continue
            settings.groq_api_key = key
            _persist("GROQ_API_KEY", key)
            engine.client.reset_models()
            renderer.success("API key updated for this session and saved to .env.")

        elif choice == "2":
            model = _ask(renderer, "Groq model", default=settings.groq_model)
            if not model:
                continue
            settings.groq_model = model
            _persist("GROQ_MODEL", model)
            engine.client.reset_models()
            renderer.success(f"Default model set to {model}.")
            if settings.debater_model or settings.critic_model or settings.judge_model:
                renderer.warn(
                    "Per-agent model overrides are set in .env and still take precedence "
                    "for those roles."
                )

        elif choice == "3":
            raw = _ask(renderer, "Temperature (0.0–2.0)", default=str(settings.groq_temperature))
            try:
                value = float(raw)
                if not 0.0 <= value <= 2.0:
                    raise ValueError
            except ValueError:
                renderer.warn("Temperature must be a number between 0.0 and 2.0.")
                continue
            settings.groq_temperature = value
            _persist("GROQ_TEMPERATURE", str(value))
            engine.client.reset_models()
            renderer.success(f"Temperature set to {value}.")

        elif choice == "4":
            settings.streaming = not settings.streaming
            _persist("DIALECT_STREAMING", "true" if settings.streaming else "false")
            renderer.success(f"Streaming {'enabled' if settings.streaming else 'disabled'}.")

        else:
            renderer.warn("Choose 1–5.")
        continue


def main_menu(engine: DebateEngine, renderer: Renderer) -> None:
    while True:
        renderer.console.clear()
        renderer.banner()
        renderer.main_menu()
        try:
            choice = Prompt.ask(
                "Select",
                choices=["1", "2", "3", "4", "5", "6"],
                default="1",
                console=renderer.console,
            )
        except (EOFError, KeyboardInterrupt):
            renderer.console.print()
            return

        if choice == "1":
            keep_running = run_auto_debate(engine, renderer)
        elif choice == "2":
            keep_running = start_new_debate(engine, renderer)
        elif choice == "3":
            keep_running = resume_debate(engine, renderer)
        elif choice == "4":
            keep_running = debate_history(engine, renderer)
        elif choice == "5":
            keep_running = settings_menu(engine, renderer)
        else:
            return
        if not keep_running:
            return
