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
    from sportspicker_ai.refusals import NotSetUp
    with pytest.raises(NotSetUp, match="region"):
        model_for(seat())
    # Fake keys: a test must never pick up the machine's real AWS login.
    session = boto3.Session(aws_access_key_id="test", aws_secret_access_key="test",
                            region_name="us-east-2")
    model = model_for(seat(options={"temperature": 0.2, "max_tokens": 900}), region="us-east-2",
                      boto_session=session)
    config = model.get_config()
    assert config["model_id"] == PRICED
    assert config["temperature"] == 0.2 and config["max_tokens"] == 900


API = "claude-haiku-5-5"


def test_an_api_seat_may_set_only_its_call_ceiling():
    # Claude 5.x on Anthropic's API rejects sampling parameters with a 400: refuse at save, not at run.
    with pytest.raises(ValueError, match="temperature"):
        seat(provider="anthropic", model_id=API, options={"temperature": 0.2})
    with pytest.raises(ValueError, match="top_p"):
        seat(provider="anthropic", model_id=API, options={"top_p": 0.9})
    assert seat(provider="anthropic", model_id=API, options={"max_tokens": 4000}).options == {"max_tokens": 4000}


def test_an_id_of_the_other_provider_is_refused_as_unpriced():
    assert seat_error(seat(provider="anthropic", model_id=API)) is None
    assert seat_error(seat(provider="anthropic", model_id=PRICED)) == f"no price is known for {PRICED}"
    assert seat_error(seat(model_id=API)) == f"no price is known for {API}"


def _client():
    import anthropic
    return anthropic.AsyncAnthropic(api_key="sk-test")


def test_an_api_seat_s_model_needs_a_client_and_caps_each_call():
    from sportspicker_ai.refusals import NotSetUp
    # How the client signs in is the install's to say (a key locally, federation
    # on a cloud), so this names neither.
    with pytest.raises(NotSetUp, match="anthropic_client") as caught:
        model_for(seat(provider="anthropic", model_id=API))
    assert "key" not in str(caught.value).lower()
    client = _client()
    model = model_for(seat(provider="anthropic", model_id=API), anthropic_client=client)
    config = model.get_config()
    assert config["model_id"] == API and config["max_tokens"] == 20000  # the run's ceiling
    assert model.client is client  # the given client, not one built from client_args
    capped = model_for(seat(provider="anthropic", model_id=API, options={"max_tokens": 900}), anthropic_client=client)
    assert capped.get_config()["max_tokens"] == 900


def test_an_api_seat_needs_no_region():
    model = model_for(seat(provider="anthropic", model_id=API), anthropic_client=_client(), region=None)
    assert model.get_config()["model_id"] == API


def test_an_api_seat_s_per_call_ceiling_must_fit_the_model():
    assert seat_error(seat(provider="anthropic", model_id="claude-haiku-4-5", max_tokens_per_run=100_000)) == (
        "claude-haiku-4-5 writes at most 64000 tokens a call; set its max_tokens option to at most that")
    assert seat_error(seat(provider="anthropic", model_id="claude-haiku-4-5", max_tokens_per_run=100_000,
                           options={"max_tokens": 8000})) is None
    assert seat_error(seat(provider="anthropic", model_id=API, max_tokens_per_run=128_000)) is None


def test_the_model_factory_reads_only_the_setting_its_seat_s_provider_needs(monkeypatch):
    from sportspicker_ai import seats as module
    seen = []
    monkeypatch.setattr(module, "model_for", lambda s, **kw: seen.append(kw) or "model")

    def no_region():
        raise AssertionError("a region was read for an anthropic seat")
    client = object()
    make = module.model_factory(bedrock_region=no_region, anthropic_client=lambda: client)
    assert make(seat(provider="anthropic", model_id=API)) == "model" and seen == [{"anthropic_client": client}]
