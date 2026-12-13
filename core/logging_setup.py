"""Logging setup.

Logs go to a rotating file so they never interfere with the Rich terminal UI
and never print prompts, arguments, or API keys.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from config import Settings

_CONFIGURED = False


def setup_logging(settings: Settings) -> logging.Logger:
    global _CONFIGURED
    root = logging.getLogger("dialect")
    if _CONFIGURED:
        return root

    settings.ensure_directories()
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    root.propagate = False

    handler = RotatingFileHandler(
        settings.log_file,
        maxBytes=1_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    )
    root.addHandler(handler)
    _CONFIGURED = True
    root.debug("Logging initialised at %s", settings.log_file)
    return root


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"dialect.{name}")
