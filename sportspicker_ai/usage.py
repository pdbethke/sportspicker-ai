# SPDX-License-Identifier: Elastic-2.0
"""
What one model call used and cost.

Cache reads
and writes are counted apart from plain input, the cost comes from a dated
price table, and an unknown price is None, never 0 (a zero would read as
"free" and pass any cap). An error keeps only our own words for it
(refusals.describe): a provider's error body can echo the prompt, and the
prompt holds members' data.

This module only measures. Writing the record is the database side's job
(the record port), which is why a call goes across as JSON.
"""
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal

from .prices import Rates, price_for
from .refusals import describe

MILLION = Decimal(1_000_000)


@dataclass(frozen=True)
class CallUsage:
    model_id: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: Decimal | None
    started_at: datetime
    ended_at: datetime
    error: str | None

    def to_json(self) -> dict:
        data = asdict(self)
        data["cost_usd"] = None if self.cost_usd is None else str(self.cost_usd)
        data["started_at"] = self.started_at.isoformat()
        data["ended_at"] = self.ended_at.isoformat()
        return data

    @classmethod
    def from_json(cls, data: dict) -> "CallUsage":
        return cls(**{**data,
                      "cost_usd": None if data["cost_usd"] is None else Decimal(data["cost_usd"]),
                      "started_at": datetime.fromisoformat(data["started_at"]),
                      "ended_at": datetime.fromisoformat(data["ended_at"])})


def cost(provider: str, model_id: str, *, input_tokens: int, output_tokens: int,
         cache_read_tokens: int, cache_write_tokens: int) -> Decimal | None:
    price = price_for(provider, model_id)
    if price is None:
        return None
    rates: Rates = price
    prompt = input_tokens + cache_read_tokens + cache_write_tokens
    if price.long_prompt is not None and prompt > price.long_prompt[0]:
        rates = price.long_prompt[1]
    total = (input_tokens * rates.input_per_mtok + output_tokens * rates.output_per_mtok
             + cache_read_tokens * rates.cache_read_per_mtok
             + cache_write_tokens * rates.cache_write_per_mtok) / MILLION
    return total.normalize() if total else Decimal("0")


def usage_from_strands(provider: str, model_id: str, usage: dict | None, *, started_at: datetime,
                       ended_at: datetime, error: BaseException | None = None) -> CallUsage:
    """A call from Strands' Usage (inputTokens, outputTokens, cacheRead/WriteInputTokens).
    No usage (the call failed before the provider answered) counts as no tokens."""
    usage = usage or {}
    tokens = dict(input_tokens=int(usage.get("inputTokens", 0) or 0),
                  output_tokens=int(usage.get("outputTokens", 0) or 0),
                  cache_read_tokens=int(usage.get("cacheReadInputTokens", 0) or 0),
                  cache_write_tokens=int(usage.get("cacheWriteInputTokens", 0) or 0))
    return CallUsage(model_id=model_id, **tokens, cost_usd=cost(provider, model_id, **tokens),
                     started_at=started_at, ended_at=ended_at,
                     error=None if error is None else describe(error))
