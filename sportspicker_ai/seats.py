# SPDX-License-Identifier: Elastic-2.0
"""
A seat: the one place a request becomes a model.

A seat is named, has no
default, and an unknown or unusable seat is refused rather than substituted.
Only Bedrock is supported. A seat says which model, how many times a decision is
asked (`samples`: the confidence is the share of answers that agree), and
how many tokens one run may spend at most (`max_tokens_per_run`, which bounds
how far a run can overshoot a club's cap). Nothing has a default.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from .prices import price_for

PROVIDERS = ("bedrock",)
#: The model options a seat may set. Anything else is refused, not ignored.
OPTIONS = frozenset({"temperature", "top_p", "max_tokens"})
MAX_SAMPLES = 9


def _whole(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Seat:
    name: str
    provider: Literal["bedrock"]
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
            raise ValueError("model_id: a seat needs a Bedrock model id")
        if not _whole(self.samples) or not 1 <= self.samples <= MAX_SAMPLES:
            raise ValueError(f"samples: a whole number from 1 to {MAX_SAMPLES}, not {self.samples!r}")
        if not _whole(self.max_tokens_per_run) or self.max_tokens_per_run < 1:
            raise ValueError(f"max_tokens_per_run: a whole number above zero, not {self.max_tokens_per_run!r}")
        unknown = set(self.options) - OPTIONS
        if unknown:
            raise ValueError(f"options: a seat may set only {', '.join(sorted(OPTIONS))}; "
                             f"not {', '.join(sorted(unknown))}")


def seat_error(seat: Seat) -> str | None:
    """Why a seat cannot be saved, or None."""
    if price_for(seat.provider, seat.model_id) is None:
        return f"no price is known for {seat.model_id}"
    return None


def model_for(seat: Seat, *, region: str, boto_session=None):
    """The seat's Strands Bedrock model. The region is required: where the
    account has Bedrock model access is the deployment's fact, not ours."""
    from strands.models.bedrock import BedrockModel

    if not region:
        raise ValueError("region: the AWS region where Bedrock model access is enabled")
    return BedrockModel(boto_session=boto_session, region_name=None if boto_session else region,
                        model_id=seat.model_id, **dict(seat.options))
