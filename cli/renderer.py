"""Rich terminal renderer for DIALECT."""

from __future__ import annotations

import time
from typing import Iterable, Sequence

from rich.align import Align
from rich.box import ROUNDED
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from core.auto_engine import AutoDebateResult
from core.engine import TurnResult
from persistence.history import DebateRecord, MessageRecord
from schemas.auto_debate import AutoSpeech
from schemas.common import DebateMode, DebateStatus
from schemas.debate import DebateSession, TurnRecord
from schemas.evaluation import DebateReport, RoundEvaluation

DIMENSION_LABELS = {
    "logical_consistency": "Logical consistency",
    "evidence_quality": "Evidence quality",
    "relevance": "Relevance",
    "argument_strength": "Argument strength",
    "objection_handling": "Objection handling",
    "intellectual_honesty": "Intellectual honesty",
}


def _clip(text: str, limit: int = 110) -> str:
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


class AssistantStream:
    """Live streaming panel for DIALECT's reply."""

    def __init__(self, renderer: "Renderer", round_number: int, *, streaming: bool) -> None:
        self.renderer = renderer
        self.console = renderer.console
        self.round_number = round_number
        self.streaming = streaming
        self.buffer = ""
        self.status = "DIALECT is thinking…"
        self._last_refresh = 0.0
        self.live = Live(
            self._panel(final=False),
            console=self.console,
            refresh_per_second=12,
            transient=False,
            vertical_overflow="visible",
        )

    def __enter__(self) -> "AssistantStream":
        self.live.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self.live.is_started:
            self.live.stop()

    def _panel(self, final: bool) -> Panel:
        if self.buffer:
            body = Markdown(self.buffer)
        else:
            body = Text("Thinking…", style="dim italic")
        subtitle = (
            f"round {self.round_number:02d}"
            if final
            else self.status
        )
        return Panel(
            body,
            title="[bold magenta]DIALECT[/bold magenta]",
            subtitle=f"[dim]{subtitle}[/dim]",
            border_style="magenta",
            box=ROUNDED,
            padding=(0, 1),
        )

    def update_status(self, status: str) -> None:
        self.status = status
        if not self.streaming or not self.buffer:
            self.live.update(self._panel(final=False))

    def add_token(self, token: str) -> None:
        self.buffer += token
        now = time.monotonic()
        if now - self._last_refresh >= 0.07:
            self._last_refresh = now
            self.live.update(self._panel(final=False))

    def finish(self, text: str) -> None:
        self.buffer = text
        self.live.update(self._panel(final=True))


class Renderer:
    def __init__(self) -> None:
        self.console = Console(highlight=False, emoji=False)

    # -- basics ----------------------------------------------------------
    def banner(self) -> None:
        title = Text("DIALECT", style="bold magenta", justify="center")
        tagline = Text("Ideas deserve a challenge.", style="italic dim", justify="center")
        self.console.print(
            Panel(
                Align.center(Group(title, tagline)),
                border_style="magenta",
                box=ROUNDED,
                padding=(1, 8),
            )
        )

    def info(self, message: str) -> None:
        self.console.print(Text(message, style="dim"))

    def success(self, message: str) -> None:
        self.console.print(Text(f"✓ {message}", style="green"))

    def warn(self, message: str) -> None:
        self.console.print(Text(f"! {message}", style="yellow"))

    def error(self, message: str, hint: str | None = None) -> None:
        body = Text(message, style="bold red")
        if hint:
            body.append("\n")
            body.append(hint, style="dim")
        self.console.print(Panel(body, title="Error", border_style="red", box=ROUNDED))

    def rule(self) -> None:
        self.console.rule(style="bright_black")

    # -- menus -----------------------------------------------------------
    def main_menu(self) -> None:
        table = Table.grid(padding=(0, 3))
        table.add_column(justify="right", style="bold magenta", width=3)
        table.add_column(style="white")
        table.add_row("1", "Auto Debate — AI vs AI, then a winner")
        table.add_row("2", "Start New Debate — you vs DIALECT")
        table.add_row("3", "Resume Previous Debate")
        table.add_row("4", "Debate History")
        table.add_row("5", "Settings")
        table.add_row("6", "Exit")
        self.console.print(Panel(table, border_style="bright_black", box=ROUNDED, padding=(0, 2)))

    def mode_menu(self, current: DebateMode | None = None) -> None:
        table = Table(
            title="Debate Modes",
            box=ROUNDED,
            border_style="bright_black",
            show_lines=False,
        )
        table.add_column("#", style="bold magenta", width=3, justify="right")
        table.add_column("Mode", style="bold")
        table.add_column("What it does", style="white")
        for index, mode in enumerate(DebateMode, start=1):
            label = mode.label + ("  ← current" if mode == current else "")
            table.add_row(str(index), label, mode.description)
        self.console.print(table)

    def help_table(self) -> None:
        rows = [
            ("/help", "Show available commands."),
            ("/exit", "Save and leave the current debate."),
            ("/conclude", "Generate the final structured debate report."),
            ("/score", "Show the current argument evaluation."),
            ("/position", "Show both sides' current positions."),
            ("/history", "Show previous debate rounds."),
            ("/mode", "Change debate mode."),
            ("/clear", "Clear the terminal and redraw the header."),
            ("/save", "Force-save the current debate."),
            ("/quit", "Save and exit DIALECT."),
        ]
        table = Table(title="Commands", box=ROUNDED, border_style="bright_black")
        table.add_column("Command", style="bold magenta", no_wrap=True)
        table.add_column("Description")
        for command, description in rows:
            table.add_row(command, description)
        self.console.print(table)
        self.console.print(
            Text(
                "Anything that does not start with '/' is sent to DIALECT as an argument.",
                style="dim",
            )
        )

    # -- debate display --------------------------------------------------
    def debate_header(self, session: DebateSession) -> None:
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="dim", width=8)
        grid.add_column(style="bold white")
        grid.add_row("TOPIC", session.topic)
        grid.add_row("MODE", session.mode.label.upper())
        grid.add_row("ROUND", f"{session.round:02d}")
        grid.add_row("AI SIDE", _clip(session.ai_position, 150))
        self.console.print(
            Panel(
                grid,
                title="[bold magenta]DIALECT[/bold magenta]",
                subtitle=f"[dim]{session.short_id} · {session.status.value}[/dim]",
                border_style="magenta",
                box=ROUNDED,
                padding=(0, 1),
            )
        )

    def opening(self, text: str) -> None:
        self.assistant_message(text, label="opening")

    # -- automatic AI vs AI debate --------------------------------------
    def auto_debate_header(self, topic: str, rounds: int) -> None:
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="dim", width=8)
        grid.add_column(style="bold white")
        grid.add_row("MOTION", topic)
        grid.add_row("FORMAT", f"PRO vs CON · {rounds} round(s) + closing statements")
        self.console.print(
            Panel(
                grid,
                title="[bold magenta]DIALECT · AI vs AI[/bold magenta]",
                subtitle="[dim]two model personas · one impartial judge[/dim]",
                border_style="magenta",
                box=ROUNDED,
                padding=(0, 1),
            )
        )

    def auto_speech(self, speech: AutoSpeech) -> None:
        is_pro = speech.side == "pro"
        color = "green" if is_pro else "red"
        side = "PRO" if is_pro else "CON"
        body: list[object] = [
            Text(speech.headline, style=f"bold {color}"),
            Markdown(speech.argument),
        ]
        if speech.evidence:
            body.extend(
                [
                    Text(""),
                    Text(
                        "Evidence / mechanisms: " + "; ".join(speech.evidence),
                        style="dim",
                    ),
                ]
            )
        if speech.concession:
            body.extend(
                [
                    Text(""),
                    Text(f"Concedes: {speech.concession}", style="yellow"),
                ]
            )
        self.console.print(
            Panel(
                Group(*body),
                title=f"[bold {color}]{side}[/bold {color}] · {speech.phase.upper()} · round {speech.round}",
                border_style=color,
                box=ROUNDED,
                padding=(0, 1),
            )
        )

    def auto_debate_result(self, result: AutoDebateResult) -> None:
        for speech in result.speeches:
            self.auto_speech(speech)

        verdict = result.verdict
        winner = {
            "pro": "PRO wins",
            "con": "CON wins",
            "draw": "Draw",
        }[verdict.winner]
        winner_style = {"pro": "bold green", "con": "bold red", "draw": "bold yellow"}[verdict.winner]

        summary = Table.grid(padding=(0, 2))
        summary.add_column(style="dim", width=16)
        summary.add_column()
        summary.add_row("Winner", Text(winner, style=winner_style))
        summary.add_row(
            "Reasoning scores",
            f"PRO {verdict.pro_score}/10 · CON {verdict.con_score}/10",
        )
        summary.add_row("Decisive factor", verdict.decisive_factor)
        self.console.print(
            Panel(
                summary,
                title="[bold magenta]Verdict[/bold magenta]",
                border_style="magenta",
                box=ROUNDED,
                padding=(1, 2),
            )
        )

        strongest = Table(box=ROUNDED, border_style="bright_black")
        strongest.add_column("PRO's strongest argument", style="green")
        strongest.add_column("CON's strongest argument", style="red")
        strongest.add_row(verdict.strongest_pro, verdict.strongest_con)
        self.console.print(strongest)

        self.console.print(
            Panel(
                Text(verdict.rationale),
                title="Why this side won",
                border_style="bright_black",
                box=ROUNDED,
                padding=(0, 1),
            )
        )
        self._section("Key clashes", verdict.key_clashes)

    def assistant_message(self, text: str, label: str = "resumed") -> None:
        self.console.print(
            Panel(
                Markdown(text),
                title=f"[bold magenta]DIALECT · {label}[/bold magenta]",
                border_style="magenta",
                box=ROUNDED,
                padding=(0, 1),
            )
        )

    def user_message(self, text: str) -> None:
        self.console.print(
            Panel(
                Markdown(text),
                title="[bold cyan]YOU[/bold cyan]",
                border_style="cyan",
                box=ROUNDED,
                padding=(0, 1),
            )
        )

    def turn(
        self,
        engine,
        session: DebateSession,
        text: str,
        *,
        streaming: bool = True,
    ) -> TurnResult | None:
        from core.exceptions import DialectError

        self.user_message(text)
        round_number = session.round + 1
        panel = AssistantStream(self, round_number, streaming=streaming)
        try:
            with panel:
                result = engine.turn(
                    session,
                    text,
                    on_token=panel.add_token if streaming else None,
                    on_status=panel.update_status,
                )
                panel.finish(result.response)
        except KeyboardInterrupt:
            raise
        except DialectError as exc:
            panel.__exit__(None, None, None)
            self.error(str(exc), exc.hint)
            return None
        except Exception as exc:  # pragma: no cover - defensive UI guard
            panel.__exit__(None, None, None)
            self.error("Unexpected failure while running the debate.", str(exc)[:240])
            return None

        for concession in result.new_concessions:
            side = "You" if concession.side == "user" else "DIALECT"
            self.console.print(
                Panel(
                    Text(f"{side} conceded: {concession.point}\n{concession.reason}", style="yellow"),
                    title="[bold yellow]Concession[/bold yellow]",
                    border_style="yellow",
                    box=ROUNDED,
                    padding=(0, 1),
                )
            )
        if result.position_changed:
            self.console.print(
                Text("  DIALECT updated its overall position.", style="italic yellow")
            )
        if result.evaluation:
            evaluation = result.evaluation
            self.console.print(
                Text(
                    f"  Round {result.round:02d} scored · You {evaluation.user.overall}/10 · "
                    f"DIALECT {evaluation.ai.overall}/10",
                    style="dim",
                )
            )
        return result

    # -- command views ---------------------------------------------------
    def score_view(self, summary, session: DebateSession) -> None:
        aggregate = summary.aggregate
        if aggregate.rounds == 0:
            self.warn("No rounds have been scored yet.")
            return

        table = Table(
            title=f"Argument Evaluation · {aggregate.rounds} judged round(s)",
            box=ROUNDED,
            border_style="bright_black",
        )
        table.add_column("Dimension", style="bold")
        table.add_column("You", justify="center", style="cyan")
        table.add_column("DIALECT", justify="center", style="magenta")
        for name, label in DIMENSION_LABELS.items():
            table.add_row(
                label,
                f"{getattr(aggregate.user, name)}/10",
                f"{getattr(aggregate.ai, name)}/10",
            )
        table.add_row(
            "[bold]Overall average[/bold]",
            f"[bold]{aggregate.user_overall:.1f}[/bold]",
            f"[bold]{aggregate.ai_overall:.1f}[/bold]",
        )
        self.console.print(table)
        self.console.print(Text(aggregate.note, style="dim"))

        latest = summary.latest
        if latest:
            self.console.print(
                Panel(
                    Group(
                        Text(f"Round {latest.round} assessment", style="bold"),
                        Text(latest.assessment),
                        Text(""),
                        Text(f"You: {latest.user.rationale}", style="cyan"),
                        Text(f"DIALECT: {latest.ai.rationale}", style="magenta"),
                    ),
                    border_style="bright_black",
                    box=ROUNDED,
                )
            )

    def position_view(self, session: DebateSession, state: dict, concessions: list) -> None:
        table = Table(title="Positions", box=ROUNDED, border_style="bright_black")
        table.add_column("", style="dim", width=12)
        table.add_column("Position")
        table.add_row("You", session.user_position)
        table.add_row("DIALECT (initial)", session.initial_ai_position)
        table.add_row("DIALECT (current)", session.ai_position)
        self.console.print(table)

        changes = state.get("position_changes", []) or []
        if changes:
            lines = [
                f"Round {change.get('round')}: {change.get('from_position')} → "
                f"{change.get('to_position')}\n({change.get('reason')})"
                for change in changes
            ]
            self.console.print(
                Panel(
                    "\n\n".join(lines),
                    title="Position changes",
                    border_style="yellow",
                    box=ROUNDED,
                )
            )
        if concessions:
            ai_count = sum(1 for row in concessions if row.side == "ai")
            user_count = sum(1 for row in concessions if row.side == "user")
            self.console.print(
                Text(
                    f"Concessions so far: DIALECT {ai_count}, you {user_count}. "
                    "Use /history or /conclude for detail.",
                    style="dim",
                )
            )

    def turns_view(self, turns: Sequence[TurnRecord]) -> None:
        if not turns:
            self.warn("No completed rounds yet.")
            return
        table = Table(title="Debate History", box=ROUNDED, border_style="bright_black")
        table.add_column("Round", justify="right", style="bold")
        table.add_column("Your claim", style="cyan")
        table.add_column("DIALECT's counter", style="magenta")
        table.add_column("Conceded", justify="center")
        table.add_column("Score", justify="center")
        for turn in turns:
            counter = turn.plan.counterarguments[0].claim if turn.plan.counterarguments else ""
            score = "—"
            if turn.evaluation:
                score = f"{turn.evaluation.user.overall}/{turn.evaluation.ai.overall}"
            table.add_row(
                str(turn.round),
                _clip(turn.analysis.main_claim, 46),
                _clip(counter, 46),
                str(len(turn.plan.concessions)) if turn.plan.concessions else "—",
                score,
            )
        self.console.print(table)
        self.console.print(Text("Score format: you / DIALECT (0–10).", style="dim"))

    def report_view(self, report: DebateReport) -> None:
        header = Table.grid(padding=(0, 2))
        header.add_column(style="dim", width=10)
        header.add_column(style="bold white")
        header.add_row("TOPIC", report.topic)
        header.add_row("VERDICT", report.verdict.label)
        header.add_row("SCORES", f"You {report.user_score}/10 · DIALECT {report.ai_score}/10")
        self.console.print(
            Panel(
                header,
                title="[bold magenta]Final Debate Report[/bold magenta]",
                border_style="magenta",
                box=ROUNDED,
                padding=(1, 2),
            )
        )

        positions = Table(title="Positions", box=ROUNDED, border_style="bright_black")
        positions.add_column("", style="dim", width=14)
        positions.add_column("Initial")
        positions.add_column("Final")
        positions.add_row("You", report.initial_positions.user, report.final_positions.user)
        positions.add_row("DIALECT", report.initial_positions.ai, report.final_positions.ai)
        self.console.print(positions)

        strongest = Table(box=ROUNDED, border_style="bright_black", show_header=True)
        strongest.add_column("Strongest argument", style="bold green")
        strongest.add_column("Weakest argument", style="bold red")
        strongest.add_row(
            f"[cyan]You[/cyan]\n{report.strongest_user_argument}",
            f"[cyan]You[/cyan]\n{report.weakest_user_argument}",
        )
        strongest.add_row(
            f"[magenta]DIALECT[/magenta]\n{report.strongest_ai_argument}",
            f"[magenta]DIALECT[/magenta]\n{report.weakest_ai_argument}",
        )
        self.console.print(strongest)

        self._section("Key objections", report.key_objections)
        self._section("Concessions", report.concessions)
        self._section("Unresolved questions", report.unresolved_questions)
        self._section("Position changes", report.position_changes)
        self.console.print(
            Panel(
                Group(
                    Text("Evaluation summary", style="bold"),
                    Text(report.evaluation_summary),
                    Text(""),
                    Text("Final assessment", style="bold"),
                    Text(report.final_assessment),
                ),
                border_style="bright_black",
                box=ROUNDED,
            )
        )

    def _section(self, title: str, items: Iterable[str]) -> None:
        values = [item for item in items if item and item.strip()]
        if not values:
            return
        body = "\n".join(f"• {item}" for item in values)
        self.console.print(
            Panel(
                Text(body),
                title=title,
                border_style="bright_black",
                box=ROUNDED,
                padding=(0, 1),
            )
        )

    # -- history / settings ---------------------------------------------
    def history_table(self, records: Sequence[DebateRecord]) -> None:
        if not records:
            self.warn("No saved debates yet.")
            return
        table = Table(title="Saved Debates", box=ROUNDED, border_style="bright_black")
        table.add_column("ID", style="bold magenta", no_wrap=True)
        table.add_column("Topic", style="white")
        table.add_column("Mode")
        table.add_column("Round", justify="right")
        table.add_column("Status")
        table.add_column("Updated", style="dim")
        for record in records:
            try:
                mode = DebateMode.from_value(record.mode).label
            except ValueError:
                mode = record.mode
            table.add_row(
                record.id[:8],
                _clip(record.topic, 44),
                mode,
                str(record.round_number),
                record.status,
                record.updated_at.replace("T", " ")[:16],
            )
        self.console.print(table)

    def history_detail(
        self,
        record: DebateRecord,
        messages: Sequence[MessageRecord],
        report: dict | None,
    ) -> None:
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="dim", width=10)
        grid.add_column()
        grid.add_row("ID", record.id)
        grid.add_row("Topic", record.topic)
        grid.add_row("Status", record.status)
        grid.add_row("Rounds", str(record.round_number))
        grid.add_row("Created", record.created_at.replace("T", " ")[:16])
        self.console.print(
            Panel(grid, title="Debate", border_style="magenta", box=ROUNDED)
        )

        for message in messages[-12:]:
            if message.role == "user":
                self.user_message(message.content)
            else:
                label = "opening" if message.round_number == 0 else f"round {message.round_number:02d}"
                self.console.print(
                    Panel(
                        Markdown(message.content),
                        title=f"[magenta]DIALECT · {label}[/magenta]",
                        border_style="magenta",
                        box=ROUNDED,
                    )
                )
        if len(messages) > 12:
            self.info(f"Showing the last 12 of {len(messages)} messages.")
        if report:
            try:
                self.report_view(DebateReport.model_validate(report))
            except Exception:
                self.warn("The stored report could not be rendered.")

    def settings_view(self, settings) -> None:
        table = Table(title="Settings", box=ROUNDED, border_style="bright_black")
        table.add_column("Setting", style="bold")
        table.add_column("Value")
        table.add_row("Groq API key", settings.masked_api_key())
        table.add_row("Model (debater)", settings.role_model("debater"))
        table.add_row("Model (critic)", settings.role_model("critic"))
        table.add_row("Model (judge)", settings.role_model("judge"))
        table.add_row("Temperature", str(settings.role_temperature("debater")))
        table.add_row("Streaming", "on" if settings.streaming else "off")
        table.add_row("Timeout", f"{settings.request_timeout:.0f}s")
        table.add_row("Retries", str(settings.max_retries))
        table.add_row("Data directory", str(settings.data_dir))
        table.add_row("Debate database", str(settings.db_path))
        table.add_row("Checkpoints", str(settings.ckpt_path))
        table.add_row("Log file", str(settings.log_file))
        self.console.print(table)
