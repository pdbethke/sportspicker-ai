# SPDX-License-Identifier: Elastic-2.0
import pytest
from botocore.exceptions import (ClientError, LoginRefreshRequired, MissingDependencyException,
                                 NoCredentialsError)

from sportspicker_ai.refusals import (EXPIRED_LOGIN, NEEDS_CRT, NEEDS_PROFILE, NO_CREDENTIALS,
                                      NO_MODEL_ACCESS, NOT_ON_ACCOUNT, THROTTLED, USE_CASE_FORM, describe)

# AWS's words, as Bedrock answered on 2026-11-29 (the first two measured, the
# rest from AWS's documented errors). A member's prompt can ride in a
# provider's message, so the tests also hold describe() to never repeating it.
AWS = {
    USE_CASE_FORM: ("ResourceNotFoundException",
                    "Model use case details have not been submitted for this account. Fill out the "
                    "Anthropic use case details form before using the model. If you have already "
                    "filled out the form, try again in 15 minutes."),
    NOT_ON_ACCOUNT: ("AccessDeniedException",
                     "anthropic.claude-haiku-5-5 is not available for this account. You can explore "
                     "other available models on Amazon Bedrock."),
    NO_MODEL_ACCESS: ("AccessDeniedException",
                      "You don't have access to the model with the specified model ID."),
    NEEDS_PROFILE: ("ValidationException",
                    "Invocation of model ID anthropic.claude-haiku-5-5 with on-demand throughput isn't "
                    "supported. Retry your request with the ID or ARN of an inference profile that "
                    "contains this model."),
    # Measured 2026-11-30: a new account whose Bedrock quotas AWS holds at 0.
    THROTTLED: ("ThrottlingException", "Too many tokens per day, please wait before trying again."),
}


def _client_error(code, message):
    return ClientError({"Error": {"Code": code, "Message": message}}, "ConverseStream")


@pytest.mark.parametrize("ours", sorted(AWS))
def test_a_known_bedrock_refusal_is_named_in_our_words(ours):
    code, message = AWS[ours]
    said = describe(_client_error(code, message))
    assert said == ours
    assert message[:30] not in said


def test_credential_failures_are_named():
    assert describe(MissingDependencyException(
        msg='Using the login credential provider requires an additional dependency. You will need '
            'to pip install "botocore[crt]" before proceeding.')) == NEEDS_CRT
    assert describe(LoginRefreshRequired()) == EXPIRED_LOGIN
    assert describe(NoCredentialsError()) == NO_CREDENTIALS


def test_every_message_fits_the_column_it_is_stored_in():
    for message in (USE_CASE_FORM, NOT_ON_ACCOUNT, NO_MODEL_ACCESS, NEEDS_PROFILE, NEEDS_CRT,
                    EXPIRED_LOGIN, NO_CREDENTIALS, THROTTLED):
        assert 0 < len(message) <= 128


def test_an_unknown_refusal_is_its_class_name_and_never_aws_text():
    said = describe(_client_error("ServiceUnavailableException", "Down: <the prompt was here>"))
    assert said in ("ClientError", "ServiceUnavailableException")
    assert "prompt" not in said


def test_a_reworded_refusal_falls_back_rather_than_guessing():
    said = describe(_client_error("ResourceNotFoundException", "Something new AWS says now"))
    assert said in ("ClientError", "ResourceNotFoundException")


def test_an_ordinary_exception_is_its_class_name():
    assert describe(ValueError("the prompt")) == "ValueError"
    assert describe(MissingDependencyException(msg="some other extra")) == "MissingDependencyException"


def test_any_throttling_is_named_whatever_aws_s_words():
    # Throttling is known by its code alone; its message varies ("per day" on a per-minute limit).
    assert describe(_client_error("ThrottlingException", "Rate exceeded: <the prompt was here>")) == THROTTLED


def test_a_throttle_mid_stream_is_named_though_its_code_is_lower_camel_case():
    # A ConverseStream error after the stream opens arrives as an event whose
    # exception type is lower camel case ("throttlingException").
    from botocore.exceptions import EventStreamError
    exc = EventStreamError({"Error": {"Code": "throttlingException", "Message": "Too many tokens"}}, "ConverseStream")
    assert describe(exc) == THROTTLED
