"""DIALECT entry point.

    python main.py

Runs the interactive CLI. No web server, no frontend, no accounts.
"""

from __future__ import annotations

import typer

from cli.interface import run_interactive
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
) -> None:
    if version:
        typer.echo(f"DIALECT {__version__}")
        raise typer.Exit()
    run_interactive()


if __name__ == "__main__":
    app()
