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
