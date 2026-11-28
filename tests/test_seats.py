# SPDX-License-Identifier: Elastic-2.0
import boto3
import pytest

from sportspicker_ai.seats import Seat, model_for, seat_error

PRICED = "global.anthropic.claude-haiku-5-5"


def seat(**overrides):
    values = dict(name="cheap", provider="bedrock", model_id=PRICED, samples=3,
                  max_tokens_per_run=20000, options={})
    values.update(overrides)
    return Seat(**values)


@pytest.mark.parametrize("field, value", [
    ("name", ""), ("model_id", ""), ("provider", "openai"), ("samples", 0),
    ("samples", 10), ("samples", True), ("max_tokens_per_run", 0),
    ("options", {"stream": True}),
])
def test_a_bad_seat_is_refused_by_field(field, value):
    with pytest.raises(ValueError, match=field):
        seat(**{field: value})


def test_every_field_is_required():
    with pytest.raises(TypeError):
        Seat(name="x", provider="bedrock", model_id=PRICED, samples=1, options={})


def test_an_unpriced_model_is_named():
    assert seat_error(seat()) is None
    assert seat_error(seat(model_id="anthropic.unknown-v9")) == "no price is known for anthropic.unknown-v9"


def test_the_model_needs_a_region_and_takes_only_the_seat_s_options():
    with pytest.raises(TypeError):
        model_for(seat())
    # Fake keys: a test must never pick up the machine's real AWS login.
    session = boto3.Session(aws_access_key_id="test", aws_secret_access_key="test",
                            region_name="us-east-2")
    model = model_for(seat(options={"temperature": 0.2, "max_tokens": 900}), region="us-east-2",
                      boto_session=session)
    config = model.get_config()
    assert config["model_id"] == PRICED
    assert config["temperature"] == 0.2 and config["max_tokens"] == 900
