# SPDX-License-Identifier: Elastic-2.0
import pytest
from botocore.exceptions import (ClientError, LoginRefreshRequired, MissingDependencyException,
                                 NoCredentialsError)

from sportspicker_ai.refusals import (ANTHROPIC_EXCHANGE_FAILED, ANTHROPIC_IDENTITY_REFUSED, ANTHROPIC_KEY_REFUSED, ANTHROPIC_NO_MODEL, ANTHROPIC_NOT_ALLOWED,
                                      EXPIRED_LOGIN, NEEDS_CRT, NEEDS_PROFILE, NO_CREDENTIALS, NO_CREDIT,
                                      NO_MODEL_ACCESS, NOT_ON_ACCOUNT, OVERLOADED, THROTTLED, USE_CASE_FORM,
                                      describe)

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
                    EXPIRED_LOGIN, NO_CREDENTIALS, THROTTLED, ANTHROPIC_KEY_REFUSED, NO_CREDIT,
                    ANTHROPIC_NO_MODEL, ANTHROPIC_NOT_ALLOWED, ANTHROPIC_IDENTITY_REFUSED,
                    ANTHROPIC_EXCHANGE_FAILED):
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


def _api_error(cls_name, status, kind, message):
    import anthropic
    import httpx
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return getattr(anthropic, cls_name)(message, response=httpx.Response(status, request=request),
                                        body={"type": "error", "error": {"type": kind, "message": message}})


# Anthropic's API, as its documented errors read (error-codes reference, read 2026-11-30).
@pytest.mark.parametrize("cls_name,status,kind,message,ours", [
    ("AuthenticationError", 401, "authentication_error", "invalid x-api-key", ANTHROPIC_KEY_REFUSED),
    ("BadRequestError", 400, "invalid_request_error",
     "Your credit balance is too low to access the Anthropic API.", NO_CREDIT),
    ("PaymentRequiredError", 402, "billing_error", "<the prompt was here>", NO_CREDIT),
    ("NotFoundError", 404, "not_found_error", "model: claude-haiku-9", ANTHROPIC_NO_MODEL),
    ("PermissionDeniedError", 403, "permission_error", "<the prompt was here>", ANTHROPIC_NOT_ALLOWED),
    ("RateLimitError", 429, "rate_limit_error", "<the prompt was here>", THROTTLED),
    # A 529 is Anthropic busy for everyone, not this account's limit: said apart.
    ("OverloadedError", 529, "overloaded_error", "<the prompt was here>", OVERLOADED),
])
def test_an_api_refusal_is_named_in_our_words(cls_name, status, kind, message, ours):
    said = describe(_api_error(cls_name, status, kind, message))
    assert said == ours and message[:20] not in said


def test_another_bad_request_is_its_class_name():
    said = describe(_api_error("BadRequestError", 400, "invalid_request_error", "<the prompt was here>"))
    assert said == "BadRequestError"


def test_strands_throttle_and_a_lost_connection():
    import anthropic
    import httpx
    from strands.types.exceptions import ModelThrottledException
    assert describe(ModelThrottledException("<the prompt was here>")) == THROTTLED
    lost = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    assert describe(lost) == "APIConnectionError"


def test_the_throttle_names_no_company():
    assert "AWS" not in THROTTLED and "Anthropic" not in THROTTLED


def test_a_setting_this_install_lacks_is_said_in_its_own_words():
    from sportspicker_ai.refusals import NotSetUp
    assert describe(NotSetUp("ANTHROPIC_API_KEY is not set on this install")) == \
        "ANTHROPIC_API_KEY is not set on this install"
    assert len(describe(NotSetUp("x" * 300))) == 128


def test_a_ceiling_above_the_model_s_limit_is_named():
    from sportspicker_ai.refusals import TOO_MANY_TOKENS
    assert describe(_api_error("BadRequestError", 400, "invalid_request_error",
                               "max_tokens: 100000 > 64000, which is the maximum allowed")) == TOO_MANY_TOKENS


@pytest.mark.parametrize("status, ours", [(401, "identity"), (403, "identity"), (500, "exchange"), (None, "exchange")])
def test_a_federated_sign_in_failure_is_named_and_never_its_text(status, ours):
    from anthropic import WorkloadIdentityError
    said = describe(WorkloadIdentityError("Token exchange failed: eyJsecret.jwt", status_code=status))
    assert said == (ANTHROPIC_IDENTITY_REFUSED if ours == "identity" else ANTHROPIC_EXCHANGE_FAILED)
    assert "eyJ" not in said


def test_api_refusals_name_no_kind_of_credential():
    # Locally an API key, on a cloud a federated sign-in: the model refusals fit both.
    assert "API key" not in ANTHROPIC_NO_MODEL and "API key" not in ANTHROPIC_NOT_ALLOWED


def test_a_setting_missing_inside_the_sdk_s_sign_in_keeps_its_words():
    # The SDK runs a caller's identity-token provider while building a request and
    # reports any failure there as "Connection error."; ours is its cause.
    import anthropic
    import httpx

    from sportspicker_ai.refusals import NotSetUp
    try:
        try:
            raise NotSetUp("AWS: outbound web identity federation is off for this account")
        except NotSetUp as missing:
            raise anthropic.APIConnectionError(request=httpx.Request("GET", "https://api.anthropic.com/v1/models")) from missing
    except anthropic.APIConnectionError as exc:
        assert describe(exc) == "AWS: outbound web identity federation is off for this account"


def test_a_lost_connection_is_still_its_class_name():
    import anthropic
    import httpx
    exc = anthropic.APIConnectionError(request=httpx.Request("GET", "https://api.anthropic.com/v1/models"))
    assert describe(exc) == "APIConnectionError"
