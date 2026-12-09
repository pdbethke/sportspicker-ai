# SPDX-License-Identifier: Elastic-2.0
"""
What an AWS account needs before its Bedrock can run an agent, checked and
done from the terminal: no console.

- The credentials work (check_credentials).
- Anthropic's use case form is in: Bedrock refuses every Claude call until it
  is, and the form can be sent through the API (UseCaseForm, form_submitted,
  submit_form). The six fields are the ones AWS documents for
  PutUseCaseForModelAccess (Bedrock user guide, "Access Amazon Bedrock
  foundation models", read 2026-11-29); their answers are the operator's and
  nothing here stores them.
- Which models this account can call now: the region's Anthropic inference
  profiles that have a price (candidate_models), each proven by one tiny
  streamed call (probe). Streamed because every run streams: on 2026-11-29 a
  non-streaming call went through without the form while the streamed one,
  rightly, did not.
- Whether AWS holds the account's per-minute quotas for a model at 0
  (quota_holds). A new account's can be, whatever AWS's default (measured
  2026-11-30: Haiku 4.5 applied 0 against a default of 10,000 requests and
  5,000,000 tokens a minute), and every call is then throttled. Only AWS
  Support lifts that: Service Quotas refuses a request at or below the
  default, and the Support API needs a paid support plan.

Anthropic's API (provider "anthropic") needs none of the AWS steps: no form,
no quota hold. Its credentials are proven by listing models, which costs nothing
(check_anthropic_access); a new account also needs prepaid credit, which only
a call can show (anthropic_probe answers NO_CREDIT). anthropic_models and
anthropic_probe are the API's twins of candidate_models and probe.

Every function takes the boto3 client it needs, so the caller decides whose
credentials and which region, and a test can stub it.
"""
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from .prices import price_for
from .refusals import describe
from .usage import CallUsage, usage_from_strands

IntendedUsers = Literal["internal", "external", "both"]
_INTENDED = {"internal": "0", "external": "1", "both": "2"}
#: The probe's whole prompt and its ceiling: a few dozen tokens, well under a cent.
PROBE_PROMPT = "Reply with the single word: ok"
PROBE_MAX_TOKENS = 16


@dataclass(frozen=True)
class UseCaseForm:
    company_name: str
    company_website: str
    intended_users: IntendedUsers
    industry: str
    other_industry: str
    use_cases: str

    def __post_init__(self):
        for name in ("company_name", "company_website", "industry", "other_industry", "use_cases"):
            if isinstance(value := getattr(self, name), str):
                object.__setattr__(self, name, value.strip())  # a pasted answer's stray spaces are not sent
        for name, limit, required in (("company_name", 128, True), ("company_website", 128, True),
                                      ("industry", 128, True), ("other_industry", 128, False),
                                      ("use_cases", 8192, True)):
            value = getattr(self, name)
            if not isinstance(value, str) or (required and not value.strip()):
                raise ValueError(f"{name}: required")
            if len(value) > limit:
                raise ValueError(f"{name}: at most {limit} characters, not {len(value)}")
        if not self.company_website.lower().startswith("https://") or not self.company_website[8:].strip():
            raise ValueError(f"company_website: a web address starting https://, not {self.company_website!r}")
        if self.industry.strip().lower() == "other" and not self.other_industry.strip():
            raise ValueError("other_industry: required when the industry is Other")
        if self.intended_users not in _INTENDED:
            raise ValueError(f"intended_users: one of {', '.join(_INTENDED)}, not {self.intended_users!r}")

    def form_data(self) -> bytes:
        """The JSON PutUseCaseForModelAccess takes (boto3 base64-encodes the blob)."""
        return json.dumps({"companyName": self.company_name, "companyWebsite": self.company_website,
                           "intendedUsers": _INTENDED[self.intended_users],
                           "industryOption": self.industry, "otherIndustryOption": self.other_industry,
                           "useCases": self.use_cases}).encode()


def _code(exc: BaseException) -> str:
    response = getattr(exc, "response", None)
    return str(((response or {}).get("Error") or {}).get("Code", "")) if isinstance(response, dict) else ""


def form_submitted(bedrock) -> bool:
    """Whether the account's use case form is in. Only "not found" means it is
    not; any other failure (no permission, throttled) propagates rather than
    passing for a missing form, which would send it again."""
    try:
        bedrock.get_use_case_for_model_access()
    except Exception as exc:
        if _code(exc) == "ResourceNotFoundException":
            return False
        raise
    return True


def submit_form(bedrock, form: UseCaseForm) -> None:
    bedrock.put_use_case_for_model_access(formData=form.form_data())


def candidate_models(bedrock) -> list[str]:
    """The region's Anthropic inference profiles that have a price, sorted.
    Claude 4.5 and later are called only through a profile; a model with no
    price could never count against a club's budget, so it is not offered."""
    ids, token = [], None
    while True:
        page = bedrock.list_inference_profiles(typeEquals="SYSTEM_DEFINED", **({"nextToken": token} if token else {}))
        ids += [p["inferenceProfileId"] for p in page.get("inferenceProfileSummaries", [])]
        token = page.get("nextToken")
        if not token:
            break
    return sorted(i for i in set(ids) if ".anthropic." in f".{i}" and price_for("bedrock", i) is not None)


@dataclass(frozen=True)
class Probe:
    provider: str
    model_id: str
    ok: bool
    reason: str | None  # refusals.describe of the failure; None when ok
    usage: CallUsage


def probe(runtime, model_id: str) -> Probe:
    """One streamed call of a few dozen tokens: can this account run this
    model right now? A refusal comes back described, never raised."""
    started, usage, error = datetime.now(timezone.utc), None, None
    try:
        response = runtime.converse_stream(
            modelId=model_id, messages=[{"role": "user", "content": [{"text": PROBE_PROMPT}]}],
            inferenceConfig={"maxTokens": PROBE_MAX_TOKENS})
        for event in response["stream"]:
            if "metadata" in event:
                usage = event["metadata"].get("usage")
    except Exception as exc:  # a refusal is the answer here, not a crash
        error = exc
    call = usage_from_strands("bedrock", model_id, usage, started_at=started, ended_at=datetime.now(timezone.utc), error=error)
    return Probe(provider="bedrock", model_id=model_id, ok=error is None, reason=call.error, usage=call)


def _key(quota_name: str) -> str:
    """A quota name as compared: case-folded, without a trailing version
    ("... Haiku 4.5 V1"), which some Bedrock quota names carry."""
    return re.sub(r"\s+v\d+$", "", quota_name.strip().casefold())


def _per_minute_quota_keys(bedrock, model_id: str) -> set[str]:
    """Service Quotas' names for a profile's per-minute limits. AWS links a
    quota to a model only by name: "US Anthropic Claude Haiku 4.5" (a
    geographic profile) is limited by "Cross-region model inference requests
    per minute for Anthropic Claude Haiku 4.5", a "Global" one by "Global
    cross-region ..."."""
    scope, _, model = bedrock.get_inference_profile(inferenceProfileIdentifier=model_id)["inferenceProfileName"].partition(" ")
    route = "Global cross-region" if scope.lower() == "global" else "Cross-region"
    return {_key(f"{route} model inference {kind} per minute for {model}") for kind in ("requests", "tokens")}


@dataclass(frozen=True)
class QuotaHolds:
    held: list[str]       # the quotas applied at 0, by AWS's name, sorted
    unmatched: list[str]  # models none of whose quotas were found by name: nothing is known about them


def quota_holds(bedrock, quotas, model_ids: list[str]) -> QuotaHolds:
    """Which of these models' per-minute quotas this account has at 0, from
    one listing of the account's Bedrock quotas. A model whose quotas match
    no name (AWS renamed them, or lists none) is reported as unmatched, never
    as not held."""
    wanted = {m: _per_minute_quota_keys(bedrock, m) for m in model_ids}
    listed, token = [], None
    while True:
        page = quotas.list_service_quotas(ServiceCode="bedrock", **({"NextToken": token} if token else {}))
        listed += page.get("Quotas", [])
        token = page.get("NextToken")
        if not token:
            break
    every = set().union(*wanted.values()) if wanted else set()
    found = {_key(q["QuotaName"]) for q in listed}
    held = sorted(q["QuotaName"] for q in listed if _key(q["QuotaName"]) in every and q["Value"] == 0)
    return QuotaHolds(held=held, unmatched=[m for m, keys in wanted.items() if not keys & found])


def check_anthropic_access(client) -> str | None:
    """None when Anthropic's API takes the client's credentials, else why not
    (refusals.describe). Listing models proves them and spends nothing."""
    try:
        next(iter(client.models.list()), None)
    except Exception as exc:
        return describe(exc)
    return None


def anthropic_models(client) -> list[str]:
    """The API's model ids these credentials may use that have a price, sorted."""
    return sorted({m.id for m in client.models.list() if price_for("anthropic", m.id) is not None})


def anthropic_probe(client, model_id: str) -> Probe:
    """One streamed call of a few dozen tokens through Anthropic's API, as probe
    is through Bedrock. A refusal comes back described, never raised."""
    started, usage, error = datetime.now(timezone.utc), None, None
    try:
        with client.messages.stream(model=model_id, max_tokens=PROBE_MAX_TOKENS,
                                    messages=[{"role": "user", "content": PROBE_PROMPT}]) as stream:
            u = stream.get_final_message().usage
            usage = {"inputTokens": u.input_tokens, "outputTokens": u.output_tokens,
                     "cacheReadInputTokens": getattr(u, "cache_read_input_tokens", 0) or 0,
                     "cacheWriteInputTokens": getattr(u, "cache_creation_input_tokens", 0) or 0}
    except Exception as exc:  # a refusal is the answer here, not a crash
        error = exc
    call = usage_from_strands("anthropic", model_id, usage, started_at=started,
                              ended_at=datetime.now(timezone.utc), error=error)
    return Probe(provider="anthropic", model_id=model_id, ok=error is None, reason=call.error, usage=call)


def check_credentials(sts) -> str | None:
    """None when the credentials work, else what is wrong (refusals.describe)."""
    try:
        sts.get_caller_identity()
    except Exception as exc:
        return describe(exc)
    return None
