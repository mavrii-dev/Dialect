"""DIALECT entry point.

    python main.py

Runs the interactive CLI. No web server, no frontend, no accounts.
"""

from __future__ import annotations

import typer

from cli.interface import run_auto_cli, run_interactive
from core import __version__

app = typer.Typer(
    add_completion=False,
    no_args_is_help=False,
    help="DIALECT — an adversarial, intellectually honest debate partner.",
)


@app.callback(invoke_without_command=True)
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-v",
        help="Show the DIALECT version and exit.",
        is_eager=True,
    ),
    topic: str | None = typer.Option(
        None,
        "--topic",
        "-t",
        help="Run an automatic AI-vs-AI debate on this topic and exit.",
    ),
    rounds: int = typer.Option(
        3,
        "--rounds",
        "-r",
        min=1,
        max=5,
        help="Number of rounds for an automatic debate.",
    ),
) -> None:
    if version:
        typer.echo(f"DIALECT {__version__}")
        raise typer.Exit()
    if topic:
        run_auto_cli(topic, rounds)
        return
    run_interactive()


if __name__ == "__main__":
    app()
