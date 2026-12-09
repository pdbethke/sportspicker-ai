# SPDX-License-Identifier: Elastic-2.0
"""
A seat: the one place a request becomes a model.

A seat is named, has no
default, and an unknown or unusable seat is refused rather than substituted.
Its provider is Bedrock or Anthropic's API (`anthropic`); nothing falls back
from one to the other. A seat says which model, how many times a decision is
asked (`samples`: the confidence is the share of answers that agree), and
how many tokens one run may spend at most (`max_tokens_per_run`, which bounds
how far a run can overshoot a club's cap). Nothing has a default.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from .prices import price_for
from .refusals import NotSetUp

PROVIDERS = ("bedrock", "anthropic")
#: The model options a seat may set, by provider. Anything else is refused,
#: not ignored. Claude 5.x on Anthropic's API rejects sampling parameters
#: with a 400, so an API seat may set only its per-call ceiling.
OPTIONS_FOR = {"bedrock": frozenset({"temperature", "top_p", "max_tokens"}),
               "anthropic": frozenset({"max_tokens"})}
MAX_SAMPLES = 9


def _whole(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Seat:
    name: str
    provider: Literal["bedrock", "anthropic"]
    model_id: str
    samples: int
    max_tokens_per_run: int
    options: Mapping[str, Any]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name: a seat needs a name")
        if self.provider not in PROVIDERS:
            raise ValueError(f"provider: must be one of {', '.join(PROVIDERS)}, not {self.provider!r}")
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id: a seat needs a model id")
        if not _whole(self.samples) or not 1 <= self.samples <= MAX_SAMPLES:
            raise ValueError(f"samples: a whole number from 1 to {MAX_SAMPLES}, not {self.samples!r}")
        if not _whole(self.max_tokens_per_run) or self.max_tokens_per_run < 1:
            raise ValueError(f"max_tokens_per_run: a whole number above zero, not {self.max_tokens_per_run!r}")
        allowed = OPTIONS_FOR[self.provider]
        unknown = set(self.options) - allowed
        if unknown:
            raise ValueError(f"options: a {self.provider} seat may set only {', '.join(sorted(allowed))}; "
                             f"not {', '.join(sorted(unknown))}")


#: The most tokens one call of each API model may write (Anthropic's models
#: overview, read 2026-11-30). An anthropic seat's calls are capped at its
#: max_tokens option, else its run ceiling, and the API refuses a cap above this.
API_OUTPUT_LIMIT = {"claude-haiku-5-5": 128_000, "claude-sonnet-5-5": 128_000, "claude-opus-5-5": 128_000,
                    "claude-haiku-4-5": 64_000, "claude-haiku-4-5-20251001": 64_000}


def call_ceiling(seat: Seat) -> int:
    """The most tokens one call of an anthropic seat may write."""
    return int(seat.options.get("max_tokens", seat.max_tokens_per_run))


def seat_error(seat: Seat) -> str | None:
    """Why a seat cannot be saved, or None."""
    if price_for(seat.provider, seat.model_id) is None:
        return f"no price is known for {seat.model_id}"
    limit = API_OUTPUT_LIMIT.get(seat.model_id) if seat.provider == "anthropic" else None
    if limit is not None and call_ceiling(seat) > limit:
        return f"{seat.model_id} writes at most {limit} tokens a call; set its max_tokens option to at most that"
    return None


def model_factory(*, bedrock_region, anthropic_client, boto_session=None):
    """seat -> its Strands model. Each reader (a no-argument callable) is
    called only for a seat of its provider, so an install sets only what its
    seats use; a reader refuses with NotSetUp, in our words."""
    def make(seat: Seat):
        if seat.provider == "anthropic":
            return model_for(seat, anthropic_client=anthropic_client())
        return model_for(seat, region=bedrock_region(), boto_session=boto_session)
    return make


def model_for(seat: Seat, *, region: str | None = None, boto_session=None, anthropic_client=None):
    """The seat's Strands model. A Bedrock seat needs the region (where the
    account has Bedrock model access is the deployment's fact, not ours); an
    Anthropic seat needs an anthropic.AsyncAnthropic client, signed in however
    the install signs in (a key, a federated identity: the caller's choice). Each call of an Anthropic seat is
    capped at its `max_tokens` option, else at the run's ceiling: the API
    requires a cap on every call, and one call can never usefully exceed
    the run's."""
    if seat.provider == "anthropic":
        from strands.models.anthropic import AnthropicModel

        if anthropic_client is None:
            raise NotSetUp("anthropic_client: an anthropic seat needs this install's Anthropic client")
        return AnthropicModel(client=anthropic_client, model_id=seat.model_id,
                              max_tokens=call_ceiling(seat))
    from strands.models.bedrock import BedrockModel

    if not region:
        raise NotSetUp("region: the AWS region where Bedrock model access is enabled")
    return BedrockModel(boto_session=boto_session, region_name=None if boto_session else region,
                        model_id=seat.model_id, **dict(seat.options))
