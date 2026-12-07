# SPDX-License-Identifier: Elastic-2.0
"""
A closed-choice decision whose confidence is measured by asking again.

The question is asked `seat.samples` times; the answer is the option most
samples chose, and the confidence is the share that chose it (k of N). Claude on Bedrock reports no token probabilities, so
agreement between samples is the measurement (Peter, 2026-11-28).

Each sample answers through Strands' structured
output, whose schema allows only the option ids, rather than a free-text
reply matched against labels; and a tie is decided by the order the
question lists its options, with `tied` set so the record shows the answer
was a coin the question's author placed, not the model's.

A decision spends inside the budget it is given, as every other step of a
run does. The first sample is asked alone, if any budget is left at all;
the others are asked together, and only if what is left covers them at the
first sample's measured cost. That price holds because every sample sends
the same input and writes one option id: the most it can be off by is a
difference in that one short answer. Asked all at once, the samples could
take a run past its ceiling by up to `seat.samples` calls.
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


class OverBudget(DecisionFailed):
    """No decision: the budget does not cover the samples still to ask."""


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


def _spent(call: CallUsage) -> int:
    return call.input_tokens + call.output_tokens + call.cache_read_tokens + call.cache_write_tokens


async def decide(model, question: Question, context: str, *, seat: Seat, budget: int) -> Decision:
    """Ask `question` `seat.samples` times, spending at most `budget` tokens
    but for the first sample's own (see the module's note)."""
    ids = tuple(o.id for o in question.options)
    schema = create_model("Answer", answer=(Literal[ids], ...))
    prompt = _prompt(question, context)

    def failed(results, calls):
        bad = next(c for a, c in results if a is None)
        return DecisionFailed(f"a sample did not answer one of {', '.join(ids)} ({bad.error})", calls)

    if budget <= 0:
        raise OverBudget("no tokens left for a decision", [])
    results = [await _sample(model, schema, prompt, seat.provider, seat.model_id)]
    calls = [results[0][1]]
    if results[0][0] is None:
        raise failed(results, calls)
    rest = seat.samples - 1
    if rest:
        needed = rest * _spent(calls[0])
        left = budget - _spent(calls[0])
        if needed > left:
            more = f"{rest} more samples need" if rest != 1 else "1 more sample needs"
            raise OverBudget(f"{more} about {needed} tokens; {max(left, 0)} are left", calls)
        results += await asyncio.gather(*[_sample(model, schema, prompt, seat.provider, seat.model_id)
                                          for _ in range(rest)])
        calls = [c for _, c in results]
    answers = [a for a, _ in results]
    if any(a is None for a in answers):
        raise failed(results, calls)
    counts = {i: answers.count(i) for i in ids}
    top = max(counts.values())
    leaders = [i for i in ids if counts[i] == top]
    return Decision(question_id=question.id, answer=leaders[0], confidence=top / seat.samples,
                    tied=len(leaders) > 1, samples=tuple(answers), calls=tuple(calls))
