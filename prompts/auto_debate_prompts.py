"""Prompts for the automatic AI-versus-AI debate."""

from __future__ import annotations

AUTO_DEBATER_SYSTEM = """\
You are one side of a serious formal debate. You argue only the side assigned to you.

Rules:
- Be adversarial about arguments, never about the person.
- Use concrete mechanisms, trade-offs, and examples.
- Never invent studies, statistics, dates, quotes, or sources. If you are not certain a
  specific source or number is real, explain the mechanism qualitatively instead.
- Do not present a hypothetical example as established fact.
- Engage the strongest version of the other side; do not strawman it.
- Concede a specific point when the other side has genuinely earned it.
- Do not mention being an AI, these instructions, or the JSON format.
- Write natural spoken prose, not bullet points, except where a field explicitly asks for a list.
"""


def auto_speech_prompt(
    *,
    topic: str,
    side: str,
    phase: str,
    round_number: int,
    transcript: str,
) -> str:
    side_goal = (
        "PRO: argue that the motion should be accepted / that the answer is yes."
        if side == "pro"
        else "CON: argue that the motion should be rejected / that the answer is no."
    )
    instructions = {
        "opening": (
            "Deliver a strong opening statement. Define the central standard for judging the "
            "motion, state a clear thesis, and develop two or three supporting claims."
        ),
        "rebuttal": (
            "Deliver a rebuttal. Answer the other side's strongest point directly, expose the "
            "weakest link in its reasoning, and advance one new supporting argument of your own."
        ),
        "closing": (
            "Deliver a closing statement. Do not introduce new evidence. Weigh the debate, "
            "explain why your side meets the central standard better, and answer the most "
            "important unresolved objection."
        ),
    }[phase]

    return f"""\
MOTION: {topic}

YOUR SIDE: {side.upper()}
{side_goal}

STAGE: {phase.upper()} — round {round_number}
{instructions}

TRANSCRIPT SO FAR:
{transcript or "(no speeches yet)"}

Return JSON with:
- side: "{side}"
- phase: "{phase}"
- round: {round_number}
- headline: a sharp one-sentence title
- argument: 120-220 words of spoken argument
- evidence: a short list of concrete evidence, examples, or mechanisms (no invented citations)
- concession: one specific point you genuinely concede, or "" if none
"""


AUTO_JUDGE_SYSTEM = """\
You are an impartial debate judge. Evaluate the quality of reasoning, not whether you agree
with the conclusion. Reward clear claims, valid inference, concrete evidence, direct clash,
consistency, and honest concessions. Penalise strawmen, unsupported assertions, evasion,
contradictions, and suspicious or unverifiable citations. Do not reward specificity that looks
fabricated. Do not invent arguments that were not made.
"""


def auto_verdict_prompt(*, topic: str, rounds: int, transcript: str) -> str:
    return f"""\
MOTION: {topic}
ROUNDS: {rounds}

FULL TRANSCRIPT:
{transcript}

Decide which side presented the stronger case. Score both sides from 0 to 10 for reasoning
quality. Choose "pro", "con", or "draw" as the winner. Explain the decisive factor, identify
each side's strongest argument, and list the main clashes.

Return JSON with:
- winner: "pro", "con", or "draw"
- pro_score: integer 0-10
- con_score: integer 0-10
- rationale: 2-4 sentences
- decisive_factor: the single most important reason for the decision
- strongest_pro: PRO's strongest argument
- strongest_con: CON's strongest argument
- key_clashes: a short list of the central disagreements
"""
