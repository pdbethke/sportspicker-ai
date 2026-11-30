# SPDX-License-Identifier: Elastic-2.0
from datetime import datetime, timezone
from decimal import Decimal

from sportspicker_ai.usage import CallUsage, cost, usage_from_strands

T0 = datetime(2030, 1, 1, tzinfo=timezone.utc)
T1 = datetime(2030, 1, 1, 0, 0, 2, tzinfo=timezone.utc)
SONNET = "global.anthropic.claude-sonnet-5-5"


def test_cost_counts_all_four_kinds_of_token():
    # 1M in at $2, 0.5M out at $10, 2M cache read at $0.10, 0.1M cache write at $2.50
    assert cost("bedrock", SONNET, input_tokens=1_000_000, output_tokens=500_000,
                cache_read_tokens=2_000_000, cache_write_tokens=100_000) == Decimal("7.45")


def test_haiku_s_long_prompt_tier_applies_to_the_whole_request():
    haiku = "global.anthropic.claude-haiku-5-5"
    short = cost("bedrock", haiku, input_tokens=100_000, output_tokens=0, cache_read_tokens=0, cache_write_tokens=0)
    long = cost("bedrock", haiku, input_tokens=60_000, output_tokens=0, cache_read_tokens=50_000, cache_write_tokens=0)
    assert short == Decimal("0.01")
    # over 100k counting cache reads: 60k at $0.50 + 50k at $0.05
    assert long == Decimal("0.0325")


def test_an_unpriced_model_costs_nothing_known_not_zero():
    assert cost("bedrock", "anthropic.unknown-v9", input_tokens=5, output_tokens=5,
                cache_read_tokens=0, cache_write_tokens=0) is None


def test_strands_usage_becomes_a_call_and_survives_json():
    call = usage_from_strands("bedrock", SONNET, {"inputTokens": 1000, "outputTokens": 200, "totalTokens": 1200,
                                       "cacheReadInputTokens": 300, "cacheWriteInputTokens": 0},
                              started_at=T0, ended_at=T1)
    assert (call.input_tokens, call.output_tokens, call.cache_read_tokens, call.cache_write_tokens) == (1000, 200, 300, 0)
    assert call.cost_usd == Decimal("0.00403")
    assert call.error is None
    assert CallUsage.from_json(call.to_json()) == call


def test_an_error_keeps_only_the_exception_s_class():
    call = usage_from_strands("bedrock", SONNET, None, started_at=T0, ended_at=T1,
                              error=RuntimeError("provider said: secret body"))
    assert call.error == "RuntimeError"
    assert call.input_tokens == 0 and call.cost_usd == Decimal("0")


def test_a_known_refusal_is_recorded_in_our_words_not_aws():
    from botocore.exceptions import ClientError

    from sportspicker_ai.refusals import USE_CASE_FORM
    refusal = ClientError({"Error": {"Code": "ResourceNotFoundException",
                                     "Message": "Model use case details have not been submitted for this account."}},
                          "ConverseStream")
    call = usage_from_strands("bedrock", SONNET, None, started_at=T0, ended_at=T1, error=refusal)
    assert call.error == USE_CASE_FORM


def test_an_api_call_is_priced_under_its_provider():
    assert cost("anthropic", "claude-sonnet-5-5", input_tokens=1_000_000, output_tokens=0,
                cache_read_tokens=0, cache_write_tokens=0) == Decimal("2")
    assert cost("bedrock", "claude-sonnet-5-5", input_tokens=1, output_tokens=0,
                cache_read_tokens=0, cache_write_tokens=0) is None
