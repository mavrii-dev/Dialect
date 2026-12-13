"""Small helpers shared by agents."""

from __future__ import annotations

import json

from pydantic import BaseModel


def to_json(value: BaseModel | dict | list | str) -> str:
    """Compact, deterministic JSON for prompt injection."""
    if isinstance(value, BaseModel):
        payload = value.model_dump(mode="json")
    else:
        payload = value
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
