# SPDX-License-Identifier: Elastic-2.0
"""
A failure in our own words.

A run or call records only what failed, never the provider's message: that
message can echo the prompt, and the prompt holds members' data. A bare class
name ("ResourceNotFoundException") is safe but tells an operator nothing, so
the refusals a first install meets are named here instead, each a fixed
sentence that fits the 128-character error columns.

Anthropic's API errors are recognised the same way, by the type in their
body (`authentication_error`) plus, where needed, a phrase.

A refusal is recognised by its error code plus a phrase of AWS's message. If
AWS rewords it, the phrase stops matching and describe() falls back to the
class name: the worst case is the old behaviour, never a wrong message.
"""
USE_CASE_FORM = ("Bedrock: Anthropic's use case form is not on file for this AWS account "
                 "(once sent, access can take 15 minutes)")
NOT_ON_ACCOUNT = ("Bedrock: this model is not available to this AWS account "
                  "(its plan or region); sportspicker ai models lists what is")
NO_MODEL_ACCESS = "Bedrock: this AWS account has no access to this model in this region"
NEEDS_PROFILE = ("Bedrock: this model is called through an inference profile "
                 "(a model id starting global. or us.)")
NEEDS_CRT = 'AWS: aws login credentials need botocore[crt] (install the cli extra)'
EXPIRED_LOGIN = "AWS: the aws login session has expired; run aws login again"
NO_CREDENTIALS = "AWS: no credentials found for this profile or machine"
THROTTLED = ("Throttled: a rate limit was reached, or the provider holds this account's quota at 0 "
             "(sportspicker ai setup checks)")
ANTHROPIC_KEY_REFUSED = "Anthropic: the API key was refused (a new one is at console.anthropic.com, API keys)"
NO_CREDIT = "Anthropic: this account has no credit (console.anthropic.com, Billing)"
ANTHROPIC_NO_MODEL = "Anthropic: this model is not available to these credentials"
ANTHROPIC_NOT_ALLOWED = "Anthropic: these credentials may not use this model or feature"
#: A federated sign-in (an identity token exchanged for an access token) that
#: Anthropic turned down: almost always a rule that does not match the token.
ANTHROPIC_IDENTITY_REFUSED = ("Anthropic: this install's identity was refused (Claude Console, Workload identity, "
                              "authentication history says why)")
ANTHROPIC_EXCHANGE_FAILED = "Anthropic: the sign-in exchange failed"
OVERLOADED = "Anthropic: the API is overloaded for everyone right now (not this account's limit); try again later"
TOO_MANY_TOKENS = "Anthropic: a call's max_tokens is over the model's limit; lower the seat's max_tokens option"

#: (error code, a phrase of AWS's message, lowercased) -> ours.
_CLIENT = (
    ("ResourceNotFoundException", "use case details have not been submitted", USE_CASE_FORM),
    ("AccessDeniedException", "is not available for this account", NOT_ON_ACCOUNT),
    ("AccessDeniedException", "don't have access to the model", NO_MODEL_ACCESS),
    ("ValidationException", "on-demand throughput isn", NEEDS_PROFILE),
    # Known by its code alone: AWS's wording varies, and says "per day" for a per-minute limit.
    # Any AWS call can throttle (Service Quotas, STS), so the message names no model.
    ("ThrottlingException", "", THROTTLED),
)


class NotSetUp(ValueError):
    """A setting this install lacks (a key, a region), raised with our own
    words, so describe() keeps them: they never hold a provider's text."""


#: Anthropic's API: (the body's error type, a phrase of its message, lowercased) -> ours.
_API = (
    ("authentication_error", "", ANTHROPIC_KEY_REFUSED),
    ("invalid_request_error", "credit balance is too low", NO_CREDIT),
    ("invalid_request_error", "max_tokens:", TOO_MANY_TOKENS),
    ("billing_error", "", NO_CREDIT),
    ("not_found_error", "", ANTHROPIC_NO_MODEL),
    ("permission_error", "", ANTHROPIC_NOT_ALLOWED),
    ("rate_limit_error", "", THROTTLED),
    ("overloaded_error", "", OVERLOADED),
)


def _classes(exc: BaseException) -> set[str]:
    return {c.__name__ for c in type(exc).__mro__}


def describe(exc: BaseException) -> str:
    """Our sentence for a known refusal, else the exception's class name."""
    if isinstance(exc, NotSetUp):
        return str(exc)[:128]
    if isinstance(exc.__cause__, NotSetUp):  # raised inside an SDK's sign-in, which wraps it ("Connection error.")
        return str(exc.__cause__)[:128]
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error") or {}
        code, message = str(error.get("Code", "")), str(error.get("Message", "")).lower()
        for want_code, phrase, ours in _CLIENT:
            # Case-blind: an error mid-stream arrives as an event typed "throttlingException".
            if code.lower() == want_code.lower() and phrase in message:
                return ours
    if "WorkloadIdentityError" in _classes(exc):  # before the body: its body can say authentication_error
        return ANTHROPIC_IDENTITY_REFUSED if getattr(exc, "status_code", None) in (401, 403) else ANTHROPIC_EXCHANGE_FAILED
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        kind, message = str(body["error"].get("type", "")), str(body["error"].get("message", "")).lower()
        for want_kind, phrase, ours in _API:
            if kind == want_kind and phrase in message:
                return ours
    names = _classes(exc)
    if "ModelThrottledException" in names:  # Strands' form of a 429 from Anthropic's API
        return THROTTLED
    if "MissingDependencyException" in names and "botocore[crt]" in str(exc):
        return NEEDS_CRT
    if "LoginRefreshRequired" in names:
        return EXPIRED_LOGIN
    if "NoCredentialsError" in names:
        return NO_CREDENTIALS
    return type(exc).__name__
