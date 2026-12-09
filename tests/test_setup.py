# SPDX-License-Identifier: Elastic-2.0
import json

import pytest
from botocore.exceptions import ClientError

from sportspicker_ai.refusals import ANTHROPIC_KEY_REFUSED, NO_CREDIT, NOT_ON_ACCOUNT, THROTTLED, USE_CASE_FORM
from sportspicker_ai.setup import (AnthropicClients, BedrockClients, SeatState, SetupStopped, check_given,
                                   check_seats, list_models, setup)

from .test_access import _Api, _api_error

HAIKU_45 = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
HAIKU_55 = "global.anthropic.claude-haiku-5-5"


def _refusal(code, message):
    return ClientError({"Error": {"Code": code, "Message": message}}, "op")


FORM_MISSING = _refusal("ResourceNotFoundException", "You have not filled out the request form.")
NOT_SUBMITTED = _refusal("ResourceNotFoundException", "Model use case details have not been submitted for this account.")
NOT_HERE = _refusal("AccessDeniedException", "anthropic.claude-haiku-5-5 is not available for this account.")
SLOWED = _refusal("ThrottlingException", "Too many tokens per day, please wait before trying again.")
US_RPM = "Cross-region model inference requests per minute for Anthropic Claude Haiku 4.5"
US_TPM = "Cross-region model inference tokens per minute for Anthropic Claude Haiku 4.5"


class Bedrock:
    def __init__(self, form_in=False, profiles=(HAIKU_45, HAIKU_55)):
        self.form_in, self.profiles, self.sent = form_in, list(profiles), []

    def get_use_case_for_model_access(self):
        if not self.form_in:
            raise FORM_MISSING
        return {"formData": b"{}"}

    def put_use_case_for_model_access(self, formData):
        self.sent.append(json.loads(formData))
        self.form_in = True

    def list_inference_profiles(self, **kw):
        return {"inferenceProfileSummaries": [{"inferenceProfileId": p} for p in self.profiles]}

    def get_inference_profile(self, inferenceProfileIdentifier):
        names = {HAIKU_45: "US Anthropic Claude Haiku 4.5", HAIKU_55: "Global Anthropic Claude Haiku 5.5"}
        return {"inferenceProfileName": names[inferenceProfileIdentifier]}


class Quotas:
    """Service Quotas: the account's applied Bedrock quotas, by name; or a refusal."""
    def __init__(self, values=None, error=None):
        self.values, self.error, self.listed = dict(values or {}), error, 0

    def list_service_quotas(self, ServiceCode, **kw):
        assert ServiceCode == "bedrock"
        self.listed += 1
        if self.error:
            raise self.error
        return {"Quotas": [{"QuotaName": n, "Value": v} for n, v in self.values.items()]}


class Runtime:
    """Answers each model id with ok or the refusal given for it."""
    def __init__(self, refusals=None):
        self.refusals, self.asked = dict(refusals or {}), []

    def converse_stream(self, modelId, **kw):
        self.asked.append(modelId)
        if modelId in self.refusals:
            raise self.refusals[modelId]
        return {"stream": iter([{"metadata": {"usage": {"inputTokens": 14, "outputTokens": 2}}}])}


class Sts:
    def __init__(self, error=None):
        self.error = error

    def get_caller_identity(self):
        if self.error:
            raise self.error
        return {"Account": "123456789012"}


class Sink:
    def __init__(self, seats=(), caps=()):
        self.seat_rows = {s.name: s for s in seats}
        self.caps, self.checks, self.written = set(caps), [], []

    def seats(self):
        return list(self.seat_rows.values())

    def set_seat(self, name, provider, model_id, samples, max_tokens_per_run):
        self.written.append(("seat", name, provider, model_id, samples, max_tokens_per_run))
        self.seat_rows[name] = SeatState(name=name, provider=provider, model_id=model_id, enabled=True,
                                         check_result=None)

    def record_check(self, name, result):
        self.checks.append((name, result))
        s = self.seat_rows[name]
        self.seat_rows[name] = SeatState(s.name, s.provider, s.model_id, s.enabled, result)

    def has_cap(self, club):
        return club in self.caps

    def set_cap(self, club, monthly_usd):
        self.written.append(("cap", club, monthly_usd))
        self.caps.add(club)


ANSWERS = {"provider": "bedrock", "company-name": "Example Picks", "company-website": "https://example.org",
           "intended-users": "external", "industry": "Entertainment", "other-industry": "",
           "use-cases": "AI members that pick games in a pick'em club.", "confirm": "yes",
           "model": HAIKU_45, "seat-name": "haiku", "samples": "3", "max-tokens-per-run": "20000",
           "monthly-usd": "5"}


def _asker(answers):
    asked = []

    def ask(key, question):
        asked.append(key)
        if key not in answers:
            raise SetupStopped(f"--{key} is required")
        return answers[key]
    ask.asked = asked
    return ask


def _for(**by_provider):
    """clients_for: the clients of each provider given; any other provider is a test failure."""
    built = []

    def clients_for(provider):
        built.append(provider)
        return by_provider[provider]
    clients_for.built = built
    return clients_for


def _run(clients, sink, answers=ANSWERS, club="demo"):
    said = []
    ask = _asker(answers)
    clients_for = clients if callable(clients) else _for(bedrock=clients)
    setup(clients_for, sink, ask, said.append, club=club)
    return said, ask.asked


def test_a_fresh_account_and_install_end_ready():
    bedrock, runtime = Bedrock(), Runtime(refusals={HAIKU_55: NOT_HERE})
    sink = Sink()
    said, asked = _run(BedrockClients(bedrock=bedrock, runtime=runtime, sts=Sts(), quotas=Quotas()), sink)
    assert bedrock.sent == [{"companyName": "Example Picks", "companyWebsite": "https://example.org",
                             "intendedUsers": "1", "industryOption": "Entertainment", "otherIndustryOption": "",
                             "useCases": "AI members that pick games in a pick'em club."}]
    assert ("seat", "haiku", "bedrock", HAIKU_45, 3, 20000) in sink.written and ("cap", "demo", "5") in sink.written
    assert sink.checks == [("haiku", "ok")]
    text = "\n".join(said)
    assert NOT_ON_ACCOUNT in text  # the refused model is shown, with why
    assert "Example Picks" in text  # the operator saw what was sent before confirming
    assert asked.index("confirm") > asked.index("use-cases")


def test_the_form_is_not_sent_without_a_typed_yes():
    bedrock = Bedrock()
    with pytest.raises(SetupStopped, match="not sent"):
        _run(BedrockClients(bedrock=bedrock, runtime=Runtime(), sts=Sts(), quotas=Quotas()), Sink(), {**ANSWERS, "confirm": "y"})
    assert bedrock.sent == []


def test_a_rerun_after_it_is_done_sends_nothing_and_asks_nothing():
    bedrock, runtime = Bedrock(form_in=True), Runtime()
    sink = Sink(seats=[SeatState("haiku", "bedrock", HAIKU_45, True, "ok")], caps={"demo"})
    said, asked = _run(BedrockClients(bedrock=bedrock, runtime=runtime, sts=Sts(), quotas=Quotas()), sink, answers={})
    assert asked == [] and bedrock.sent == [] and sink.written == []
    assert runtime.asked == [HAIKU_45] and sink.checks == [("haiku", "ok")]  # re-proven, cheaply


def test_just_after_the_form_access_may_lag_and_setup_says_come_back():
    runtime = Runtime(refusals={HAIKU_45: NOT_SUBMITTED, HAIKU_55: NOT_SUBMITTED})
    sink = Sink()
    with pytest.raises(SetupStopped, match="15 minutes"):
        _run(BedrockClients(bedrock=Bedrock(), runtime=runtime, sts=Sts(), quotas=Quotas()), sink)
    assert sink.written == [] and sink.checks == []


def test_an_existing_seat_bedrock_refuses_is_recorded_and_stops():
    sink = Sink(seats=[SeatState("haiku", "bedrock", HAIKU_55, True, None)])
    with pytest.raises(SetupStopped, match="haiku"):
        _run(BedrockClients(bedrock=Bedrock(form_in=True), runtime=Runtime(refusals={HAIKU_55: NOT_HERE}), sts=Sts(), quotas=Quotas()),
             sink, answers={})
    assert sink.checks == [("haiku", NOT_ON_ACCOUNT)]


def test_a_model_not_offered_is_refused():
    with pytest.raises(SetupStopped, match="not one this account can call"):
        _run(BedrockClients(bedrock=Bedrock(form_in=True), runtime=Runtime(refusals={HAIKU_55: NOT_HERE}), sts=Sts(), quotas=Quotas()),
             Sink(), {**ANSWERS, "model": HAIKU_55})


def test_bad_credentials_stop_before_anything_but_the_provider_is_asked():
    from botocore.exceptions import LoginRefreshRequired
    ask = _asker({"provider": "bedrock"})
    with pytest.raises(SetupStopped, match="aws login"):
        setup(_for(bedrock=BedrockClients(bedrock=Bedrock(), runtime=Runtime(), sts=Sts(error=LoginRefreshRequired()),
                                          quotas=Quotas())), Sink(), ask, lambda s: None, club="demo")
    assert ask.asked == ["provider"]  # whose credentials depends on it


def test_a_missing_answer_with_no_prompt_names_itself_and_sends_nothing():
    bedrock = Bedrock()
    answers = {k: v for k, v in ANSWERS.items() if k != "company-website"}
    with pytest.raises(SetupStopped, match="--company-website"):
        _run(BedrockClients(bedrock=bedrock, runtime=Runtime(), sts=Sts(), quotas=Quotas()), Sink(), answers)
    assert bedrock.sent == []


def test_a_bad_number_is_refused_naming_it():
    with pytest.raises(SetupStopped, match="samples"):
        _run(BedrockClients(bedrock=Bedrock(form_in=True), runtime=Runtime(), sts=Sts(), quotas=Quotas()), Sink(), {**ANSWERS, "samples": "three"})


def test_without_a_club_no_budget_is_asked():
    sink = Sink()
    said, asked = _run(BedrockClients(bedrock=Bedrock(form_in=True), runtime=Runtime(), sts=Sts(), quotas=Quotas()), sink, club=None)
    assert "monthly-usd" not in asked and not any(w[0] == "cap" for w in sink.written)


def test_list_models_probes_each_candidate_and_check_seats_records_each():
    runtime = Runtime(refusals={HAIKU_55: NOT_HERE})
    probes = list_models("bedrock", _for(bedrock=BedrockClients(bedrock=Bedrock(), runtime=runtime, sts=Sts(), quotas=Quotas())),
                         lambda s: None)
    assert {(p.model_id, p.ok) for p in probes} == {(HAIKU_45, True), (HAIKU_55, False)}
    sink = Sink(seats=[SeatState("a", "bedrock", HAIKU_45, True, None), SeatState("b", "bedrock", HAIKU_55, True, None),
                       SeatState("off", "bedrock", HAIKU_45, False, None)])
    check_seats(_for(bedrock=BedrockClients(bedrock=Bedrock(), runtime=runtime, sts=Sts(), quotas=Quotas())), sink,
                lambda s: None)
    assert sink.checks == [("a", "ok"), ("b", NOT_ON_ACCOUNT)]


def test_an_asker_can_say_which_answer_is_missing():
    from sportspicker_ai.setup import NeedAnswer, answers_only
    ask = answers_only({"company-name": "Example Picks"})
    assert ask("company-name", "Company") == "Example Picks"
    with pytest.raises(NeedAnswer) as caught:
        ask("company-website", "Website (a project or GitHub page will do)")
    assert (caught.value.key, caught.value.question) == ("company-website", "Website (a project or GitHub page will do)")
    assert isinstance(caught.value, SetupStopped) and "--company-website" in str(caught.value)
    with pytest.raises(NeedAnswer, match="--yes"):
        ask("confirm", "Type yes to send it")


def test_an_existing_seat_refused_just_after_the_form_says_come_back():
    sink = Sink(seats=[SeatState("haiku", "bedrock", HAIKU_45, True, None)])
    with pytest.raises(SetupStopped, match="15 minutes"):
        _run(BedrockClients(bedrock=Bedrock(), runtime=Runtime(refusals={HAIKU_45: NOT_SUBMITTED}), sts=Sts(), quotas=Quotas()), sink)


def test_an_existing_seat_refused_for_good_says_how_to_replace_it():
    sink = Sink(seats=[SeatState("old", "bedrock", HAIKU_55, True, None)])
    with pytest.raises(SetupStopped) as caught:
        _run(BedrockClients(bedrock=Bedrock(form_in=True), runtime=Runtime(refusals={HAIKU_55: NOT_HERE}), sts=Sts(), quotas=Quotas()),
             sink, answers={})
    assert "sportspicker ai seat disable old" in str(caught.value) and NOT_ON_ACCOUNT in str(caught.value)


def test_a_new_account_aws_holds_at_zero_is_told_to_open_a_support_case():
    runtime = Runtime(refusals={HAIKU_45: SLOWED, HAIKU_55: NOT_HERE})
    quotas = Quotas({US_RPM: 0.0, US_TPM: 0.0})
    sink = Sink()
    with pytest.raises(SetupStopped) as caught:
        _run(BedrockClients(bedrock=Bedrock(form_in=True), runtime=runtime, sts=Sts(), quotas=quotas), sink, answers={"provider": "bedrock"})
    said = str(caught.value)
    assert US_RPM in said and US_TPM in said and "support case" in said and "Account and billing" in said
    assert sink.written == []


def test_an_existing_seat_held_at_zero_is_not_told_to_switch_it_off():
    sink = Sink(seats=[SeatState("haiku", "bedrock", HAIKU_45, True, None)])
    with pytest.raises(SetupStopped) as caught:
        _run(BedrockClients(bedrock=Bedrock(form_in=True), runtime=Runtime(refusals={HAIKU_45: SLOWED}), sts=Sts(),
                     quotas=Quotas({US_RPM: 0.0, US_TPM: 0.0})), sink, answers={})
    assert "support case" in str(caught.value) and "seat disable" not in str(caught.value)
    assert sink.checks == [("haiku", THROTTLED)]


def test_a_passing_rate_limit_says_try_again_and_keeps_the_seat():
    sink = Sink(seats=[SeatState("haiku", "bedrock", HAIKU_45, True, None)])
    with pytest.raises(SetupStopped) as caught:
        _run(BedrockClients(bedrock=Bedrock(form_in=True), runtime=Runtime(refusals={HAIKU_45: SLOWED}), sts=Sts(),
                     quotas=Quotas({US_RPM: 50.0, US_TPM: 200000.0})), sink, answers={})
    said = str(caught.value)
    assert "a minute" in said and "seat disable" not in said and "support case" not in said


def test_other_industry_is_asked_only_when_the_industry_is_other():
    bedrock = Bedrock()
    answers = {k: v for k, v in ANSWERS.items() if k != "other-industry"}
    said, asked = _run(BedrockClients(bedrock=bedrock, runtime=Runtime(), sts=Sts(), quotas=Quotas()), Sink(), answers)
    assert "other-industry" not in asked and bedrock.sent[0]["otherIndustryOption"] == ""
    with pytest.raises(SetupStopped, match="--other-industry"):
        _run(BedrockClients(bedrock=Bedrock(), runtime=Runtime(), sts=Sts(), quotas=Quotas()), Sink(),
             {**answers, "industry": "Other"})


def test_a_seat_refused_for_the_form_does_not_say_to_run_what_just_ran():
    # Right after setup sends the form, the seat's check still meets the form refusal.
    assert "submits it" not in USE_CASE_FORM and "15 minutes" in USE_CASE_FORM


def test_quotas_that_cannot_be_read_say_which_permissions_setup_needs():
    denied = _refusal("AccessDeniedException", "User arn:aws:iam::123456789012:user/x is not authorized")
    sink = Sink(seats=[SeatState("haiku", "bedrock", HAIKU_45, True, None)])
    with pytest.raises(SetupStopped) as caught:
        _run(BedrockClients(bedrock=Bedrock(form_in=True), runtime=Runtime(refusals={HAIKU_45: SLOWED}), sts=Sts(),
                     quotas=Quotas(error=denied)), sink, answers={})
    said = str(caught.value)
    assert "servicequotas:ListServiceQuotas" in said and "bedrock:GetInferenceProfile" in said
    assert "support case" in said and "123456789012" not in said


def test_quotas_found_under_no_name_say_so_rather_than_retry_forever():
    sink = Sink(seats=[SeatState("haiku", "bedrock", HAIKU_45, True, None)])
    with pytest.raises(SetupStopped) as caught:
        _run(BedrockClients(bedrock=Bedrock(form_in=True), runtime=Runtime(refusals={HAIKU_45: SLOWED}), sts=Sts(),
                     quotas=Quotas({})), sink, answers={})
    said = str(caught.value)
    assert "could not tell" in said and "support case" in said and "a minute" not in said


def test_two_throttled_models_list_the_quotas_once():
    quotas = Quotas({US_RPM: 0.0})
    runtime = Runtime(refusals={HAIKU_45: SLOWED, HAIKU_55: SLOWED})
    with pytest.raises(SetupStopped, match="support case"):
        _run(BedrockClients(bedrock=Bedrock(form_in=True), runtime=runtime, sts=Sts(), quotas=quotas), Sink(), answers={"provider": "bedrock"})
    assert quotas.listed == 1


def test_a_throttle_is_not_blamed_on_a_model():
    # describe() names every ThrottlingException, including Service Quotas' or STS's own.
    assert "model" not in THROTTLED


def test_a_throttled_seat_s_stop_still_names_the_other_seats_refusals():
    sink = Sink(seats=[SeatState("haiku", "bedrock", HAIKU_45, True, None), SeatState("new", "bedrock", HAIKU_55, True, None)])
    with pytest.raises(SetupStopped) as caught:
        _run(BedrockClients(bedrock=Bedrock(form_in=True), runtime=Runtime(refusals={HAIKU_45: SLOWED, HAIKU_55: NOT_HERE}),
                     sts=Sts(), quotas=Quotas({US_RPM: 0.0})), sink, answers={})
    said = str(caught.value)
    assert "support case" in said and "new (bedrock): " + NOT_ON_ACCOUNT in said


@pytest.mark.parametrize("given", [
    {"industry": "Entertainment", "other-industry": "Sports"},
    {"other-industry": "Sports"},  # an industry still to be asked may not be Other
])
def test_an_other_industry_without_an_industry_of_other_is_refused_not_dropped(given):
    with pytest.raises(SetupStopped, match="--other-industry"):
        check_given(given)


@pytest.mark.parametrize("given", [
    {"industry": "Other", "other-industry": "Sports"},
    {"industry": "Entertainment", "other-industry": ""},
    {"industry": "Entertainment", "other-industry": None},
    {},
])
def test_answers_that_fit_together_pass(given):
    check_given(given)


API_HAIKU = "claude-haiku-5-5"
API_ANSWERS = {"provider": "anthropic", "model": API_HAIKU, "seat-name": "haiku", "samples": "3",
               "max-tokens-per-run": "20000", "monthly-usd": "5"}


def test_an_api_install_needs_only_its_client_no_aws_and_no_form():
    api = _Api(models=[API_HAIKU, "claude-sonnet-5-5"])
    clients_for = _for(anthropic=AnthropicClients(client=api))
    sink = Sink()
    said, asked = _run(clients_for, sink, API_ANSWERS)
    assert clients_for.built and set(clients_for.built) == {"anthropic"}  # never AWS
    assert not any(k.startswith("company") or k == "confirm" for k in asked)
    assert ("seat", "haiku", "anthropic", API_HAIKU, 3, 20000) in sink.written and ("cap", "demo", "5") in sink.written
    assert sink.checks == [("haiku", "ok")]
    assert "Anthropic: connected" in said


def test_a_refused_key_stops_before_anything_is_asked_or_written():
    api = _Api(error=_api_error("AuthenticationError", 401, "authentication_error", "invalid x-api-key"))
    sink = Sink()
    with pytest.raises(SetupStopped, match="API key was refused"):
        _run(_for(anthropic=AnthropicClients(client=api)), sink, API_ANSWERS)
    assert sink.written == []


def test_an_account_with_no_credit_is_told_where_to_add_it():
    broke = _api_error("BadRequestError", 400, "invalid_request_error",
                       "Your credit balance is too low to access the Anthropic API.")
    api = _Api(models=[API_HAIKU], refusals={API_HAIKU: broke})
    sink = Sink()
    with pytest.raises(SetupStopped) as caught:
        _run(_for(anthropic=AnthropicClients(client=api)), sink, API_ANSWERS)
    assert NO_CREDIT in str(caught.value) and sink.written == []


def test_a_throttled_api_seat_says_wait_and_names_no_aws_step():
    slowed = _api_error("RateLimitError", 429, "rate_limit_error", "<the prompt>")
    sink = Sink(seats=[SeatState("haiku", "anthropic", API_HAIKU, True, None)])
    with pytest.raises(SetupStopped) as caught:
        _run(_for(anthropic=AnthropicClients(client=_Api(models=[API_HAIKU], refusals={API_HAIKU: slowed}))),
             sink, answers={})
    said = str(caught.value)
    assert "a minute" in said and "support case" not in said and "AWS" not in said
    assert sink.checks == [("haiku", THROTTLED)]


def test_an_overloaded_api_says_it_is_anthropic_busy_not_a_rate_limit():
    from sportspicker_ai.refusals import OVERLOADED
    busy = _api_error("OverloadedError", 529, "overloaded_error", "<the prompt>")
    sink = Sink(seats=[SeatState("haiku", "anthropic", API_HAIKU, True, None)])
    with pytest.raises(SetupStopped) as caught:
        _run(_for(anthropic=AnthropicClients(client=_Api(models=[API_HAIKU], refusals={API_HAIKU: busy}))),
             sink, answers={})
    said = str(caught.value)
    assert "overloaded" in said and "rate limit" not in said and "switch" not in said.lower()
    assert sink.checks == [("haiku", OVERLOADED)]


def test_the_provider_is_asked_only_with_no_enabled_seat_and_must_be_one_we_know():
    with pytest.raises(SetupStopped, match="--provider"):
        _run(_for(), Sink(), {**API_ANSWERS, "provider": "openai"})
    sink = Sink(seats=[SeatState("haiku", "anthropic", API_HAIKU, True, "ok")], caps={"demo"})
    said, asked = _run(_for(anthropic=AnthropicClients(client=_Api(models=[API_HAIKU]))), sink, answers={})
    assert "provider" not in asked


def test_seats_of_both_providers_build_each_provider_s_clients_once():
    bedrock = BedrockClients(bedrock=Bedrock(form_in=True), runtime=Runtime(), sts=Sts(), quotas=Quotas())
    clients_for = _for(bedrock=bedrock, anthropic=AnthropicClients(client=_Api(models=[API_HAIKU])))
    sink = Sink(seats=[SeatState("a", "bedrock", HAIKU_45, True, None), SeatState("b", "anthropic", API_HAIKU, True, None),
                       SeatState("c", "bedrock", HAIKU_45, True, None)], caps={"demo"})
    _run(clients_for, sink, answers={})
    assert sorted(clients_for.built) == ["anthropic", "bedrock"]
    assert sink.checks == [("a", "ok"), ("b", "ok"), ("c", "ok")]


# Final review fixes.
def test_a_refused_api_seat_is_not_blamed_on_bedrock():
    gone = _api_error("NotFoundError", 404, "not_found_error", "model: claude-haiku-5-5")
    sink = Sink(seats=[SeatState("api", "anthropic", API_HAIKU, True, None)])
    with pytest.raises(SetupStopped) as caught:
        _run(_for(anthropic=AnthropicClients(client=_Api(models=[API_HAIKU], refusals={API_HAIKU: gone}))),
             sink, answers={})
    said = str(caught.value)
    assert "Bedrock" not in said and "api (anthropic)" in said and "seat disable api" in said


def test_with_no_credit_the_stop_says_it_once_and_blames_no_provider():
    broke = _api_error("BadRequestError", 400, "invalid_request_error",
                       "Your credit balance is too low to access the Anthropic API.")
    sink = Sink(seats=[SeatState("a", "anthropic", API_HAIKU, True, None),
                       SeatState("b", "anthropic", "claude-sonnet-5-5", True, None)])
    api = _Api(models=[API_HAIKU], refusals={API_HAIKU: broke, "claude-sonnet-5-5": broke})
    with pytest.raises(SetupStopped) as caught:
        _run(_for(anthropic=AnthropicClients(client=api)), sink, answers={})
    said = str(caught.value)
    assert said.count(NO_CREDIT) == 1 and "Bedrock" not in said


def test_a_held_bedrock_seat_names_the_other_seat_s_own_provider():
    gone = _api_error("NotFoundError", 404, "not_found_error", "model")
    clients_for = _for(bedrock=BedrockClients(bedrock=Bedrock(form_in=True), runtime=Runtime(refusals={HAIKU_45: SLOWED}),
                                              sts=Sts(), quotas=Quotas({US_RPM: 0.0})),
                       anthropic=AnthropicClients(client=_Api(models=[API_HAIKU], refusals={API_HAIKU: gone})))
    sink = Sink(seats=[SeatState("h", "bedrock", HAIKU_45, True, None), SeatState("api", "anthropic", API_HAIKU, True, None)])
    with pytest.raises(SetupStopped) as caught:
        _run(clients_for, sink, answers={})
    said = str(caught.value)
    assert "support case" in said and "api (anthropic)" in said and "Bedrock also" not in said


def test_an_api_seat_whose_calls_would_exceed_the_model_s_output_limit_is_refused_before_saving():
    api = _Api(models=["claude-haiku-4-5"])
    sink = Sink()
    with pytest.raises(SetupStopped, match="64000"):
        _run(_for(anthropic=AnthropicClients(client=api)), sink,
             {**API_ANSWERS, "model": "claude-haiku-4-5", "max-tokens-per-run": "100000"})
    assert sink.written == []


def test_a_given_provider_that_differs_from_the_seats_in_use_is_refused_not_dropped():
    from sportspicker_ai.setup import check_provider
    sink = Sink(seats=[SeatState("h", "bedrock", HAIKU_45, True, "ok")])
    with pytest.raises(SetupStopped, match="--provider anthropic"):
        check_provider("anthropic", sink)
    check_provider("bedrock", sink)
    check_provider(None, sink)
    check_provider("anthropic", Sink())
