# SPDX-License-Identifier: Elastic-2.0
"""
What a Bedrock model costs, per million tokens, dated.

A seat may name only a model with a price here (seats.seat_error): a call
whose cost is unknown could never count against a club's spend cap.

Source, read 2026-11-28: Anthropic's pricing page
(platform.claude.com/docs/en/about-claude/pricing), which gives the global
price and says "Regional and multi-region endpoints include a 10 percent
premium over global endpoints" for Bedrock from the 4.5 models on. AWS's own
Bedrock pricing page did not render its Claude 5.5 table that day, so these
are Anthropic's figures; check them against the AWS page before trusting a
spend report to the cent. Cache writes are the 5-minute rate.

A model id with no profile prefix (an in-region id) is priced as a regional
profile: the higher of the two, so a cap errs toward stopping early.

Claude Haiku 4.5 (read from the same page 2026-11-29) is here because the
first account it ran on could call no 5.5 model yet. Its Bedrock id carries a
date and version, and price_for matches ids exactly.

Haiku 5.5 charges more for a prompt over 100,000 tokens (the whole request,
cache reads and writes included): `long_prompt` holds that tier.
"""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

AS_OF = date(2026, 11, 28)
REGIONAL_PREMIUM = Decimal("1.1")
_REGIONAL = ("us.", "eu.", "apac.", "jp.", "au.", "ca.")


@dataclass(frozen=True)
class Rates:
    input_per_mtok: Decimal
    output_per_mtok: Decimal
    cache_read_per_mtok: Decimal
    cache_write_per_mtok: Decimal

    def times(self, factor: Decimal) -> "Rates":
        return Rates(*(v * factor for v in (self.input_per_mtok, self.output_per_mtok,
                                            self.cache_read_per_mtok, self.cache_write_per_mtok)))


@dataclass(frozen=True)
class Price(Rates):
    as_of: date
    #: (threshold in prompt tokens, the rates above it), or None.
    long_prompt: tuple[int, Rates] | None = None


def _d(*values: str) -> tuple[Decimal, ...]:
    return tuple(Decimal(v) for v in values)


#: Keyed by the base model id; profiles are derived in price_for.
PRICES: dict[str, Price] = {
    "anthropic.claude-haiku-5-5": Price(
        *_d("0.10", "0.50", "0.01", "0.125"), as_of=AS_OF,
        long_prompt=(100_000, Rates(*_d("0.50", "2.50", "0.05", "0.625")))),
    "anthropic.claude-sonnet-5-5": Price(*_d("2", "10", "0.10", "2.50"), as_of=AS_OF),
    "anthropic.claude-opus-5-5": Price(*_d("4", "20", "0.20", "5"), as_of=AS_OF),
    "anthropic.claude-haiku-4-5-20251001-v1:0": Price(*_d("1", "5", "0.10", "1.25"), as_of=date(2026, 11, 29)),
}


def price_for(model_id: str) -> Price | None:
    """The price of a model id as Bedrock takes it: a base id, a `global.`
    profile (the base price) or a regional profile (a tenth more)."""
    if model_id.startswith("global."):
        return PRICES.get(model_id[len("global."):])
    factor = REGIONAL_PREMIUM
    base = model_id
    for prefix in _REGIONAL:
        if model_id.startswith(prefix):
            base = model_id[len(prefix):]
            break
    price = PRICES.get(base)
    if price is None:
        return None
    rates = price.times(factor)
    long = None
    if price.long_prompt is not None:
        long = (price.long_prompt[0], price.long_prompt[1].times(factor))
    return Price(rates.input_per_mtok, rates.output_per_mtok, rates.cache_read_per_mtok,
                 rates.cache_write_per_mtok, as_of=price.as_of, long_prompt=long)
