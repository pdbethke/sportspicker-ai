# SPDX-License-Identifier: Elastic-2.0
"""
A closed-choice decision whose confidence is measured by asking again.

The question is asked `seat.samples` times, all at once; the
answer is the option most samples chose, and the confidence is the share
that chose it (k of N). Claude on Bedrock reports no token probabilities, so
agreement between samples is the measurement (Peter, 2026-11-28).

Each sample answers through Strands' structured
output, whose schema allows only the option ids, rather than a free-text
reply matched against labels; and a tie is decided by the order the
question lists its options, with `tied` set so the record shows the answer
was a coin the question's author placed, not the model's.
"""
import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from pydantic import create_model

from .seats import Seat
from .usage import CallUsage, usage_from_strands

SYSTEM_PROMPT = ("You answer one multiple-choice question about a sports game. "
                 "Use only the context given. Answer with exactly one of the option ids.")
MAX_OPTIONS = 26


@dataclass(frozen=True)
class Option:
    id: str
    label: str


@dataclass(frozen=True)
class Question:
    id: str
    prompt: str
    options: tuple[Option, ...]

    def __post_init__(self):
        ids = [o.id for o in self.options]
        if not 2 <= len(ids) <= MAX_OPTIONS:
            raise ValueError(f"options: a question has 2 to {MAX_OPTIONS} options, not {len(ids)}")
        if len(set(ids)) != len(ids):
            raise ValueError("options: each option id appears once")


@dataclass(frozen=True)
class Decision:
    question_id: str
    answer: str
    confidence: float
    tied: bool
    samples: tuple[str, ...]
    calls: tuple[CallUsage, ...]


class DecisionFailed(Exception):
    """No decision; `calls` are the calls made, which still cost money."""

    def __init__(self, reason: str, calls: list[CallUsage]):
        super().__init__(reason)
        self.calls = tuple(calls)


def _prompt(question: Question, context: str) -> str:
    lines = ["CONTEXT:", context, "", f"QUESTION: {question.prompt}", "OPTIONS:"]
    lines += [f"{o.id}: {o.label}" for o in question.options]
    return "\n".join(lines)


async def _sample(model, schema, prompt: str, provider: str, model_id: str) -> tuple[str | None, CallUsage]:
    started = datetime.now(timezone.utc)
    usage = None
    try:
        output = None
        async for event in model.structured_output(
                schema, [{"role": "user", "content": [{"text": prompt}]}], system_prompt=SYSTEM_PROMPT):
            if "stop" in event:
                usage = event["stop"][2]
            if "output" in event:
                output = event["output"]
        return output.answer, usage_from_strands(provider, model_id, usage, started_at=started,
                                                 ended_at=datetime.now(timezone.utc))
    except Exception as exc:  # the call is still a cost; the decision fails below
        return None, usage_from_strands(provider, model_id, usage, started_at=started,
                                        ended_at=datetime.now(timezone.utc), error=exc)


async def decide(model, question: Question, context: str, *, seat: Seat) -> Decision:
    ids = tuple(o.id for o in question.options)
    schema = create_model("Answer", answer=(Literal[ids], ...))
    prompt = _prompt(question, context)
    results = await asyncio.gather(*[_sample(model, schema, prompt, seat.provider, seat.model_id)
                                     for _ in range(seat.samples)])
    answers = [a for a, _ in results]
    calls = [c for _, c in results]
    if any(a is None for a in answers):
        failed = next(c for a, c in results if a is None)
        raise DecisionFailed(f"a sample did not answer one of {', '.join(ids)} ({failed.error})", calls)
    counts = {i: answers.count(i) for i in ids}
    top = max(counts.values())
    leaders = [i for i in ids if counts[i] == top]
    return Decision(question_id=question.id, answer=leaders[0], confidence=top / seat.samples,
                    tied=len(leaders) > 1, samples=tuple(answers), calls=tuple(calls))
