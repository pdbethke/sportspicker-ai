# SPDX-License-Identifier: Elastic-2.0
from datetime import date
from decimal import Decimal

from sportspicker_ai.prices import PRICES, price_for


def test_global_is_the_base_price_and_a_regional_profile_costs_a_tenth_more():
    base = price_for("global.anthropic.claude-sonnet-5-5")
    assert base.input_per_mtok == Decimal("2") and base.output_per_mtok == Decimal("10")
    us = price_for("us.anthropic.claude-sonnet-5-5")
    assert us.input_per_mtok == Decimal("2.2") and us.output_per_mtok == Decimal("11")
    assert price_for("eu.anthropic.claude-sonnet-5-5") == us


def test_an_unknown_model_has_no_price():
    assert price_for("anthropic.unknown-v9") is None
    assert price_for("us.anthropic.unknown-v9") is None


def test_every_price_is_dated_and_not_in_the_future():
    assert PRICES
    assert all(p.as_of <= date.today() for p in PRICES.values())


def test_haiku_4_5_is_priced_under_its_dated_bedrock_id():
    base = price_for("global.anthropic.claude-haiku-4-5-20251001-v1:0")
    assert (base.input_per_mtok, base.output_per_mtok, base.cache_read_per_mtok,
            base.cache_write_per_mtok) == (Decimal("1"), Decimal("5"), Decimal("0.10"), Decimal("1.25"))
    assert base.long_prompt is None and base.as_of == date(2026, 11, 29)
    us = price_for("us.anthropic.claude-haiku-4-5-20251001-v1:0")
    assert us.input_per_mtok == Decimal("1.1") and us.output_per_mtok == Decimal("5.5")
