# SPDX-License-Identifier: Elastic-2.0
"""
The seam between a run and the database it may not touch.

A run happens where the internet is (Bedrock, outside sources) and the
database is not. Everything it needs from SportsPicker, and everything it
leaves behind, crosses a `Port`: admit the run, call a SportsPicker tool,
record what was spent and decided, and (for the schedule) list what is due.
On AWS each method is a Lambda invoke into the VPC; on a laptop it is a call
in the same process. The port decides what an agent may do: a write tool
acts for the agent's own membership or club, whatever the model asked.
"""
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal, Protocol

from .decide import Decision
from .seats import Seat
from .usage import CallUsage

Job = Literal["play", "suggest", "recap", "chat"]


@dataclass(frozen=True)
class AdmitRequest:
    job: Job
    agent_slug: str | None
    club_id: int | None
    #: The member's bearer token for suggest/chat/recap; None for a scheduled play.
    bearer: str | None
    run_id: str
    period_id: int | None
    match_id: int | None
    message: str | None


@dataclass(frozen=True)
class SourceSpec:
    slug: str
    url: str
    #: Where the secret is kept (a Secrets Manager name, or an environment
    #: variable on a laptop) and which header carries it; both None for none.
    secret_ref: str | None
    header_name: str | None


@dataclass(frozen=True)
class AgentSpec:
    run_id: str
    agent_id: int
    club_id: int
    membership_id: int | None
    name: str
    instructions: str
    seat: Seat
    tools: tuple[str, ...]
    sources: tuple[SourceSpec, ...]
    job: Job
    period_id: int | None
    match_id: int | None
    message: str | None


@dataclass(frozen=True)
class RunOutcome:
    status: Literal["done", "failed"]
    reply: str | None
    error: str | None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class RecordedDecision:
    """A decision and the game it was about."""
    period_id: int | None
    match_id: int
    decision: Decision


#: The HTTP status each refusal answers with, wherever a run is asked for.
REFUSAL_STATUS = {"ai_not_set_up": 409, "agent_not_found": 404, "not_found": 404, "agent_disabled": 409,
                  "seat_disabled": 409, "not_assigned": 409, "not_granted": 403, "not_signed_in": 401,
                  "no_cap": 409, "over_budget": 402, "bad_request": 400, "not_playable": 409}


class AdmitRefused(Exception):
    """The database side would not admit the run. `code` is stable
    (ai_not_set_up, agent_not_found, not_granted, over_budget, ...);
    `message` is what the member is shown."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass(frozen=True)
class DueRun:
    agent_slug: str
    club_id: int
    period_id: int


class Port(Protocol):
    async def admit(self, request: AdmitRequest) -> AgentSpec: ...

    async def tool(self, run_id: str, name: str, args: dict) -> dict: ...

    async def record(self, run_id: str, calls: list[CallUsage], decisions: list[RecordedDecision],
                     outcome: RunOutcome) -> None: ...

    async def due(self, within: timedelta) -> list[DueRun]: ...
