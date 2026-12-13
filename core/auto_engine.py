"""Automatic AI-versus-AI debate runner.

This path is intentionally separate from the interactive user-versus-AI engine:
the user supplies only a motion, two model personas debate it, and a judge picks
the winner. Nothing is persisted; the CLI renders the full exchange and verdict.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from core.exceptions import DialectError
from core.llm import LLMClient
from prompts import auto_debate_prompts as P
from schemas.auto_debate import AutoSpeech, AutoVerdict

StageCallback = Callable[[str], None]


@dataclass
class AutoDebateResult:
    topic: str
    rounds: int
    speeches: list[AutoSpeech]
    verdict: AutoVerdict

    @property
    def pro_speeches(self) -> list[AutoSpeech]:
        return [speech for speech in self.speeches if speech.side == "pro"]

    @property
    def con_speeches(self) -> list[AutoSpeech]:
        return [speech for speech in self.speeches if speech.side == "con"]


def build_transcript(speeches: list[AutoSpeech]) -> str:
    if not speeches:
        return ""
    blocks: list[str] = []
    for speech in speeches:
        evidence = "; ".join(item.strip() for item in speech.evidence if item.strip())
        concession = speech.concession.strip()
        block = (
            f"[{speech.side.upper()} · {speech.phase.upper()} · ROUND {speech.round}] "
            f"{speech.headline}\n{speech.argument.strip()}"
        )
        if evidence:
            block += f"\nEvidence/mechanisms: {evidence}"
        if concession:
            block += f"\nConceded: {concession}"
        blocks.append(block)
    return "\n\n".join(blocks)


class AutoDebateRunner:
    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def run(
        self,
        topic: str,
        *,
        rounds: int = 3,
        on_stage: StageCallback | None = None,
    ) -> AutoDebateResult:
        topic = (topic or "").strip()
        if len(topic) < 3:
            raise DialectError("Please enter a topic of at least 3 characters.")
        if not 1 <= rounds <= 5:
            raise DialectError("Rounds must be between 1 and 5.")

        speeches: list[AutoSpeech] = []
        for side in ("pro", "con"):
            speeches.append(
                self._speak(
                    topic=topic,
                    side=side,
                    phase="opening",
                    round_number=1,
                    speeches=speeches,
                    on_stage=on_stage,
                )
            )

        for round_number in range(2, rounds + 1):
            for side in ("pro", "con"):
                speeches.append(
                    self._speak(
                        topic=topic,
                        side=side,
                        phase="rebuttal",
                        round_number=round_number,
                        speeches=speeches,
                        on_stage=on_stage,
                    )
                )

        for side in ("pro", "con"):
            speeches.append(
                self._speak(
                    topic=topic,
                    side=side,
                    phase="closing",
                    round_number=rounds,
                    speeches=speeches,
                    on_stage=on_stage,
                )
            )

        self._stage(on_stage, "The judge is deciding the winner")
        verdict = self.client.structured(
            "judge",
            AutoVerdict,
            P.AUTO_JUDGE_SYSTEM,
            P.auto_verdict_prompt(
                topic=topic,
                rounds=rounds,
                transcript=build_transcript(speeches),
            ),
        )
        return AutoDebateResult(topic=topic, rounds=rounds, speeches=speeches, verdict=verdict)

    def _speak(
        self,
        *,
        topic: str,
        side: str,
        phase: str,
        round_number: int,
        speeches: list[AutoSpeech],
        on_stage: StageCallback | None,
    ) -> AutoSpeech:
        side_label = "PRO" if side == "pro" else "CON"
        self._stage(on_stage, f"{side_label} is preparing its {phase} · round {round_number}")
        speech = self.client.structured(
            "debater",
            AutoSpeech,
            P.AUTO_DEBATER_SYSTEM,
            P.auto_speech_prompt(
                topic=topic,
                side=side,
                phase=phase,
                round_number=round_number,
                transcript=build_transcript(speeches),
            ),
        )
        speech = speech.model_copy(
            update={
                "side": side,
                "phase": phase,
                "round": round_number,
                "headline": speech.headline.strip(),
                "argument": speech.argument.strip(),
                "evidence": [item.strip() for item in speech.evidence if item.strip()],
                "concession": speech.concession.strip(),
            }
        )
        if not speech.argument:
            raise DialectError(
                "A debate persona produced an empty speech.",
                hint="Retry the automatic debate.",
            )
        return speech

    @staticmethod
    def _stage(callback: StageCallback | None, message: str) -> None:
        if callback:
            callback(message)
