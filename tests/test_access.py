# SPDX-License-Identifier: Elastic-2.0
import json

import boto3
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber

from sportspicker_ai.access import (UseCaseForm, candidate_models, check_credentials, form_submitted,
                                    probe, quota_holds, submit_form)
from sportspicker_ai.refusals import NOT_ON_ACCOUNT, USE_CASE_FORM

HAIKU_45 = "us.anthropic.claude-haiku-4-5-20251001-v1:0"


def _client(service):
    # Fake keys: a stubbed client must never reach the machine's real AWS login.
    session = boto3.Session(aws_access_key_id="test", aws_secret_access_key="test", region_name="us-east-2")
    return session.client(service)


def _form(**overrides):
    fields = dict(company_name="Example Picks", company_website="https://example.org",
                  intended_users="external", industry="Entertainment", other_industry="",
                  use_cases="AI members that pick games in a club's pick'em contest.")
    return UseCaseForm(**{**fields, **overrides})


def test_the_form_sends_exactly_aws_s_six_fields():
    data = json.loads(_form().form_data())
    assert data == {"companyName": "Example Picks", "companyWebsite": "https://example.org",
                    "intendedUsers": "1", "industryOption": "Entertainment", "otherIndustryOption": "",
                    "useCases": "AI members that pick games in a club's pick'em contest."}
    assert json.loads(_form(intended_users="internal").form_data())["intendedUsers"] == "0"
    assert json.loads(_form(intended_users="both").form_data())["intendedUsers"] == "2"


@pytest.mark.parametrize("field,value,named", [
    ("company_name", "", "company_name"),
    ("company_name", "x" * 129, "company_name"),
    ("company_website", "", "company_website"),
    ("company_website", "sportspicker", "company_website"),  # a real run's answer, 2026-11-29
    ("company_website", "http://example.org", "company_website"),
    ("industry", " ", "industry"),
    ("other_industry", "x" * 129, "other_industry"),
    ("use_cases", "", "use_cases"),
    ("use_cases", "x" * 8193, "use_cases"),
    ("intended_users", "everyone", "intended_users"),
])
def test_a_bad_answer_is_refused_naming_its_field(field, value, named):
    with pytest.raises(ValueError, match=named):
        _form(**{field: value})


def test_whether_the_form_is_in_and_sending_it():
    bedrock = _client("bedrock")
    with Stubber(bedrock) as stub:
        stub.add_client_error("get_use_case_for_model_access", service_error_code="ResourceNotFoundException",
                              service_message="You have not filled out the request form.", http_status_code=404)
        assert form_submitted(bedrock) is False
        stub.add_response("get_use_case_for_model_access", {"formData": b'{"companyName": "x"}'})
        assert form_submitted(bedrock) is True
        stub.add_response("put_use_case_for_model_access", {}, {"formData": _form().form_data()})
        submit_form(bedrock, _form())
        stub.assert_no_pending_responses()


def test_another_failure_checking_the_form_is_not_taken_for_missing():
    bedrock = _client("bedrock")
    with Stubber(bedrock) as stub:
        stub.add_client_error("get_use_case_for_model_access", service_error_code="AccessDeniedException",
                              service_message="not authorized", http_status_code=403)
        with pytest.raises(ClientError):
            form_submitted(bedrock)


def _profile(pid):
    return {"inferenceProfileName": pid, "inferenceProfileArn": f"arn:aws:bedrock:us-east-2::inference-profile/{pid}",
            "models": [{"modelArn": "arn:aws:bedrock:us-east-2::foundation-model/m"}], "inferenceProfileId": pid, "status": "ACTIVE", "type": "SYSTEM_DEFINED"}


def test_the_candidates_are_the_region_s_priced_anthropic_profiles():
    bedrock = _client("bedrock")
    with Stubber(bedrock) as stub:
        stub.add_response("list_inference_profiles",
                          {"inferenceProfileSummaries": [_profile(HAIKU_45), _profile("us.amazon.nova-pro-v1:0"),
                                                         _profile("us.anthropic.claude-unknown-9")],
                           "nextToken": "page2"}, {"typeEquals": "SYSTEM_DEFINED"})
        stub.add_response("list_inference_profiles",
                          {"inferenceProfileSummaries": [_profile("global.anthropic.claude-haiku-5-5")]},
                          {"typeEquals": "SYSTEM_DEFINED", "nextToken": "page2"})
        assert candidate_models(bedrock) == ["global.anthropic.claude-haiku-5-5", HAIKU_45]


class _Runtime:
    """bedrock-runtime's converse_stream: a list of events, or an error raised
    when called or while streaming."""
    def __init__(self, events=(), raises=None, raises_mid=None):
        self.events, self.raises, self.raises_mid, self.calls = list(events), raises, raises_mid, []

    def converse_stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.raises:
            raise self.raises

        def stream():
            yield from self.events
            if self.raises_mid:
                raise self.raises_mid
        return {"stream": stream()}


def _refusal(code, message):
    return ClientError({"Error": {"Code": code, "Message": message}}, "ConverseStream")


def test_a_probe_that_answers_is_ok_with_its_usage_and_cost():
    runtime = _Runtime(events=[{"messageStart": {"role": "assistant"}},
                               {"contentBlockDelta": {"delta": {"text": "ok"}}},
                               {"messageStop": {"stopReason": "end_turn"}},
                               {"metadata": {"usage": {"inputTokens": 14, "outputTokens": 4}}}])
    result = probe(runtime, HAIKU_45)
    assert result.ok and result.reason is None
    assert (result.usage.input_tokens, result.usage.output_tokens) == (14, 4)
    assert result.usage.cost_usd > 0
    (sent,) = runtime.calls
    assert sent["modelId"] == HAIKU_45 and sent["inferenceConfig"]["maxTokens"] <= 16


def test_a_refused_probe_says_why_in_our_words():
    result = probe(_Runtime(raises=_refusal("ResourceNotFoundException",
                                            "Model use case details have not been submitted for this account.")),
                   HAIKU_45)
    assert not result.ok and result.reason == USE_CASE_FORM and result.usage.cost_usd == 0
    mid = probe(_Runtime(events=[{"messageStart": {"role": "assistant"}}],
                         raises_mid=_refusal("AccessDeniedException", "x is not available for this account.")),
                HAIKU_45)
    assert not mid.ok and mid.reason == NOT_ON_ACCOUNT


def test_a_stream_without_usage_still_counts_as_ok():
    result = probe(_Runtime(events=[{"contentBlockDelta": {"delta": {"text": "ok"}}}]), HAIKU_45)
    assert result.ok and result.usage.input_tokens == 0


def test_credentials():
    sts = _client("sts")
    with Stubber(sts) as stub:
        stub.add_response("get_caller_identity", {"UserId": "u", "Account": "123456789012",
                                                  "Arn": "arn:aws:sts::123456789012:assumed-role/r/s"})
        assert check_credentials(sts) is None
        stub.add_client_error("get_caller_identity", service_error_code="ExpiredToken",
                              service_message="The security token included in the request is expired")
        assert check_credentials(sts) in ("ClientError", "ExpiredToken")


def _quota(name, value):
    return {"ServiceCode": "bedrock", "QuotaCode": "L-" + str(abs(hash(name)) % 10**8), "QuotaName": name,
            "Value": value, "Adjustable": True}


# AWS's quota names, as Service Quotas listed them on 2026-11-30.
US_RPM = "Cross-region model inference requests per minute for Anthropic Claude Haiku 4.5"
US_TPM = "Cross-region model inference tokens per minute for Anthropic Claude Haiku 4.5"
GLOBAL_TPM = "Global cross-region model inference tokens per minute for Anthropic Claude Haiku 4.5"
OTHER = "Cross-region model inference tokens per minute for Anthropic Claude Haiku 5.5"


def _profile_named(pid, name):
    return {"inferenceProfileName": name, "inferenceProfileId": pid, "status": "ACTIVE", "type": "SYSTEM_DEFINED",
            "inferenceProfileArn": f"arn:aws:bedrock:us-east-2::inference-profile/{pid}",
            "models": [{"modelArn": "arn:aws:bedrock:us-east-1::foundation-model/m"}]}


def test_quota_holds_names_the_per_minute_quotas_aws_set_to_0_listing_once_for_every_model():
    bedrock, quotas = _client("bedrock"), _client("service-quotas")
    gpid = "global.anthropic.claude-haiku-4-5-20251001-v1:0"
    with Stubber(bedrock) as b, Stubber(quotas) as q:
        b.add_response("get_inference_profile", _profile_named(HAIKU_45, "US Anthropic Claude Haiku 4.5"),
                       {"inferenceProfileIdentifier": HAIKU_45})
        b.add_response("get_inference_profile", _profile_named(gpid, "Global Anthropic Claude Haiku 4.5"),
                       {"inferenceProfileIdentifier": gpid})
        q.add_response("list_service_quotas", {"Quotas": [_quota(US_RPM, 0.0), _quota(OTHER, 0.0)], "NextToken": "p2"},
                       {"ServiceCode": "bedrock"})
        q.add_response("list_service_quotas", {"Quotas": [_quota(US_TPM, 0.0), _quota(GLOBAL_TPM, 5000000.0)]},
                       {"ServiceCode": "bedrock", "NextToken": "p2"})
        holds = quota_holds(bedrock, quotas, [HAIKU_45, gpid])
        q.assert_no_pending_responses()  # one listing (two pages), not one per model
    # Only these models' quotas, each on its own route; a nonzero one is not held.
    assert (holds.held, holds.unmatched) == ([US_RPM, US_TPM], [])


def test_a_model_whose_quotas_match_no_name_is_reported_not_taken_for_unheld():
    bedrock, quotas = _client("bedrock"), _client("service-quotas")
    with Stubber(bedrock) as b, Stubber(quotas) as q:
        b.add_response("get_inference_profile", _profile_named(HAIKU_45, "US Anthropic Claude Haiku 4.5"),
                       {"inferenceProfileIdentifier": HAIKU_45})
        q.add_response("list_service_quotas", {"Quotas": [_quota(OTHER, 0.0)]}, {"ServiceCode": "bedrock"})
        holds = quota_holds(bedrock, quotas, [HAIKU_45])
    assert (holds.held, holds.unmatched) == ([], [HAIKU_45])


def test_quota_names_match_whatever_their_case_or_version_suffix():
    bedrock, quotas = _client("bedrock"), _client("service-quotas")
    renamed = "Cross-Region model inference tokens per minute for Anthropic Claude Haiku 4.5 V1"
    with Stubber(bedrock) as b, Stubber(quotas) as q:
        b.add_response("get_inference_profile", _profile_named(HAIKU_45, "US Anthropic Claude Haiku 4.5"),
                       {"inferenceProfileIdentifier": HAIKU_45})
        q.add_response("list_service_quotas", {"Quotas": [_quota(renamed, 0.0)]}, {"ServiceCode": "bedrock"})
        assert quota_holds(bedrock, quotas, [HAIKU_45]).held == [renamed]


def test_an_industry_of_other_needs_its_name():
    with pytest.raises(ValueError, match="other_industry"):
        _form(industry="Other", other_industry=" ")
    assert json.loads(_form(industry="Other", other_industry="Sports").form_data())["otherIndustryOption"] == "Sports"


def test_answers_are_trimmed_and_the_scheme_may_be_any_case():
    data = json.loads(_form(company_website=" HTTPS://example.org ", company_name=" Example Picks\n").form_data())
    assert (data["companyWebsite"], data["companyName"]) == ("HTTPS://example.org", "Example Picks")
    with pytest.raises(ValueError, match="company_website"):
        _form(company_website="https://   ")


class _Api:
    """Anthropic's SDK client, as access uses it: models.list and messages.stream."""
    def __init__(self, models=(), error=None, refusals=None, usage=None):
        self._models, self._error, self._refusals = list(models), error, refusals or {}
        self._usage = usage or {"input_tokens": 14, "output_tokens": 2, "cache_read_input_tokens": 0,
                                "cache_creation_input_tokens": 0}
        self.streamed = []
        self.models = self
        self.messages = self

    def list(self):
        if self._error:
            raise self._error
        return iter([type("M", (), {"id": m}) for m in self._models])

    def stream(self, *, model, max_tokens, messages):
        self.streamed.append((model, max_tokens))
        api = self

        class Stream:
            def __enter__(self):
                if model in api._refusals:
                    raise api._refusals[model]
                return self

            def __exit__(self, *a):
                return False

            def get_final_message(self):
                return type("Msg", (), {"usage": type("U", (), dict(api._usage))})
        return Stream()


def _api_error(cls_name, status, kind, message):
    import anthropic
    import httpx
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return getattr(anthropic, cls_name)(message, response=httpx.Response(status, request=request),
                                        body={"type": "error", "error": {"type": kind, "message": message}})


def test_access_is_proven_by_listing_models_which_costs_nothing():
    from sportspicker_ai.access import check_anthropic_access
    from sportspicker_ai.refusals import ANTHROPIC_KEY_REFUSED
    assert check_anthropic_access(_Api(models=["claude-haiku-5-5"])) is None
    refused = _Api(error=_api_error("AuthenticationError", 401, "authentication_error", "invalid x-api-key"))
    assert check_anthropic_access(refused) == ANTHROPIC_KEY_REFUSED


def test_a_refused_federated_sign_in_is_in_our_words():
    from anthropic import WorkloadIdentityError

    from sportspicker_ai.access import check_anthropic_access
    from sportspicker_ai.refusals import ANTHROPIC_IDENTITY_REFUSED
    refused = _Api(error=WorkloadIdentityError("rule mismatch for eyJsecret", status_code=401))
    assert check_anthropic_access(refused) == ANTHROPIC_IDENTITY_REFUSED


def test_the_api_s_models_offered_are_the_priced_ones_sorted():
    from sportspicker_ai.access import anthropic_models
    api = _Api(models=["claude-sonnet-5-5", "claude-haiku-5-5", "claude-mythos-9", "claude-haiku-4-5-20251001"])
    assert anthropic_models(api) == ["claude-haiku-4-5-20251001", "claude-haiku-5-5", "claude-sonnet-5-5"]


def test_an_api_probe_is_one_tiny_streamed_call_with_its_cost():
    from sportspicker_ai.access import PROBE_MAX_TOKENS, anthropic_probe
    api = _Api(usage={"input_tokens": 1_000_000, "output_tokens": 0, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0})
    p = anthropic_probe(api, "claude-sonnet-5-5")
    assert (p.provider, p.ok, p.reason) == ("anthropic", True, None)
    assert p.usage.input_tokens == 1_000_000 and str(p.usage.cost_usd) == "2"
    assert api.streamed == [("claude-sonnet-5-5", PROBE_MAX_TOKENS)]


def test_an_api_probe_refused_says_why_and_never_raises():
    from sportspicker_ai.access import anthropic_probe
    from sportspicker_ai.refusals import NO_CREDIT
    broke = _api_error("BadRequestError", 400, "invalid_request_error",
                       "Your credit balance is too low to access the Anthropic API.")
    p = anthropic_probe(_Api(refusals={"claude-haiku-5-5": broke}), "claude-haiku-5-5")
    assert (p.ok, p.reason, p.usage.input_tokens) == (False, NO_CREDIT, 0)
