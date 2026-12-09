# SPDX-License-Identifier: Elastic-2.0
"""
From a fresh install to a seat its provider has answered, in one re-runnable flow.

    provider -> credentials -> (Bedrock: use case form) -> a seat (from the
    models this account can call) -> proven -> the club's budget

The provider is the operator's answer (no default), asked only when no seat
is enabled; an existing seat already says its own. Anthropic's API needs only
its key. Clients are built through `clients_for(provider)`, called only for
the providers in use, so an install with only API seats never needs AWS
credentials.

Each step looks first and does only what is missing, so running it again
resumes where it stopped and, once everything is done, asks nothing and sends
nothing (it only re-proves the seats, a few dozen tokens each). Every answer
is the operator's: `ask(key, question)` returns it, from a flag or a prompt,
or raises SetupStopped naming the flag when there is no one to ask. Nothing
has a default.

The database is behind `Sink`, because an AWS install reaches it only
through its ops function while a local one reaches it directly; the Bedrock
half runs where the operator's AWS credentials are, in both.
"""
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from . import access
from .prices import price_for
from .refusals import NO_CREDIT, OVERLOADED, THROTTLED, USE_CASE_FORM, describe
from .seats import API_OUTPUT_LIMIT

Ask = Callable[[str, str], str]
Say = Callable[[str], None]


class SetupStopped(Exception):
    """Setup cannot go on; the message says what to do."""


class NeedAnswer(SetupStopped):
    """An answer nobody gave. Where the flow runs with no one to prompt (an
    AWS install's agent function), the caller asks `question`, adds the answer
    under `key` and runs the flow again; it resumes where it stopped."""

    def __init__(self, key: str, question: str):
        self.key, self.question = key, question
        super().__init__(f"{flag(key)} is required: {question}")


def flag(key: str) -> str:
    """The command-line flag that gives the answer `key`."""
    return "--yes" if key == "confirm" else f"--{key}"


def answers_only(given: dict) -> Ask:
    """An asker with no one to prompt: an answer given, else NeedAnswer."""
    def ask(key: str, question: str) -> str:
        if given.get(key) is not None:
            return str(given[key])
        raise NeedAnswer(key, question)
    return ask


def check_given(given: dict) -> None:
    """Refuse answers that cannot go together, rather than drop one unsaid.
    --other-industry is AWS's field for an industry of Other, so it comes
    with --industry Other (an industry still to be asked may not be Other)."""
    other = given.get("other-industry")
    if other is not None and str(other).strip() and str(given.get("industry") or "").strip().lower() != "other":
        raise SetupStopped("--other-industry is only for an industry of Other: give --industry Other with it, "
                           "or leave it out")


@dataclass(frozen=True)
class BedrockClients:
    bedrock: object   # boto3 "bedrock": the use case form, the inference profiles
    runtime: object   # boto3 "bedrock-runtime": the probes
    sts: object       # boto3 "sts": the credentials
    quotas: object    # boto3 "service-quotas": whether AWS holds a model's quotas at 0


@dataclass(frozen=True)
class AnthropicClients:
    client: object    # anthropic.Anthropic, signed in by the caller: the access check, the models, the probes


ClientsFor = Callable[[str], "BedrockClients | AnthropicClients"]
PROVIDERS = ("bedrock", "anthropic")


@dataclass(frozen=True)
class SeatState:
    name: str
    provider: str
    model_id: str
    enabled: bool
    check_result: str | None


class Sink(Protocol):
    def seats(self) -> list[SeatState]: ...
    def set_seat(self, name: str, provider: str, model_id: str, samples: int, max_tokens_per_run: int) -> None: ...
    def record_check(self, name: str, result: str) -> None: ...
    def has_cap(self, club: str) -> bool: ...
    def set_cap(self, club: str, monthly_usd: str) -> None: ...


FORM_QUESTIONS = (
    ("company-name", "Company or project name (sent to AWS and Anthropic)"),
    ("company-website", "Website, starting https:// (a project or GitHub page will do)"),
    ("intended-users", "Who will use it: internal, external or both"),
    ("industry", "Industry"),
    ("other-industry", "Which industry, since the one above is Other"),
    ("use-cases", "What the AI is for"),
)


def _price(provider: str, model_id: str) -> str:
    p = price_for(provider, model_id)
    return f"${p.input_per_mtok.normalize()} in / ${p.output_per_mtok.normalize()} out per million tokens"


def _line(probe: access.Probe) -> str:
    status = "works" if probe.ok else f"refused: {probe.reason}"
    return f"  {probe.model_id} ({_price(probe.provider, probe.model_id)}): {status}; this check cost ${probe.usage.cost_usd}"


def credentials(provider: str, clients, say: Say) -> None:
    if provider == "anthropic":
        if (wrong := access.check_anthropic_access(clients.client)) is not None:
            raise SetupStopped(wrong)
        say("Anthropic: connected")
        return
    if (wrong := access.check_credentials(clients.sts)) is not None:
        raise SetupStopped(wrong)
    say("AWS credentials: ok")


def form(clients: BedrockClients, ask: Ask, say: Say) -> None:
    """Send Anthropic's use case form if this account has not."""
    if access.form_submitted(clients.bedrock):
        say("Anthropic's use case form: already submitted")
        return
    say("Bedrock refuses Claude until this AWS account submits Anthropic's use case form. Its answers:")
    answers = {}
    for key, question in FORM_QUESTIONS:
        if key == "other-industry" and answers["industry"].strip().lower() != "other":
            answers[key] = ""  # AWS's field for an industry of Other; not asked otherwise
            continue
        answers[key] = ask(key, question)
    try:
        filled = access.UseCaseForm(
            company_name=answers["company-name"], company_website=answers["company-website"],
            intended_users=answers["intended-users"], industry=answers["industry"],
            other_industry=answers["other-industry"], use_cases=answers["use-cases"])
    except ValueError as exc:
        raise SetupStopped(str(exc).replace("_", "-", 1)) from None
    say("This goes to AWS and Anthropic:\n" + "\n".join(f"  {k}: {v}" for k, v in answers.items()))
    if ask("confirm", "Type yes to send it") != "yes":
        raise SetupStopped("the use case form was not sent; Bedrock will refuse Claude until it is")
    access.submit_form(clients.bedrock, filled)
    say("Anthropic's use case form: sent (Bedrock can take 15 minutes to let calls through)")


def _probe(provider: str, clients, model_id: str) -> access.Probe:
    if provider == "anthropic":
        return access.anthropic_probe(clients.client, model_id)
    return access.probe(clients.runtime, model_id)


def list_models(provider: str, clients_for: ClientsFor, say: Say) -> list[access.Probe]:
    """Probe each priced Claude model this account may use and show the outcome."""
    clients = clients_for(provider)
    ids = (access.anthropic_models(clients.client) if provider == "anthropic"
           else access.candidate_models(clients.bedrock))
    probes = [_probe(provider, clients, m) for m in ids]
    say("Models:" if probes else "No priced Claude model is available")
    for p in probes:
        say(_line(p))
    return probes


def check_seats(clients_for: ClientsFor, sink: Sink, say: Say) -> list[tuple[SeatState, access.Probe]]:
    """Probe each enabled seat's model and keep the outcome on the seat. Each
    provider's clients are built once, and only for a provider in use."""
    built, done = {}, []
    for seat in (s for s in sink.seats() if s.enabled):
        if seat.provider not in built:
            built[seat.provider] = clients_for(seat.provider)
        p = _probe(seat.provider, built[seat.provider], seat.model_id)
        sink.record_check(seat.name, "ok" if p.ok else p.reason)
        say(f"seat {seat.name}:" + _line(p)[1:])
        done.append((seat, p))
    return done


def _whole(ask: Ask, key: str, question: str) -> int:
    value = ask(key, question)
    try:
        return int(value)
    except ValueError:
        raise SetupStopped(f"{key}: a whole number, not {value!r}") from None


#: Where an account owner opens an AWS Support case (Basic support, free).
SUPPORT_CASE_URL = "https://support.console.aws.amazon.com/support/home#/case/create"


def _stop_for(clients_for: ClientsFor, probes: list[access.Probe]) -> SetupStopped | None:
    """Why no model answered, when it is something to wait out or fix outside
    setup rather than a model this account cannot have; None otherwise."""
    if probes and all(p.reason == USE_CASE_FORM for p in probes):
        return SetupStopped("Bedrock has not let this account's calls through yet; after submitting the "
                            "use case form it can take 15 minutes. Run setup again then.")
    if probes and all(p.reason == NO_CREDIT for p in probes):
        return SetupStopped(f"{NO_CREDIT}. Add credit there, then run setup again.")
    throttled = [p.model_id for p in probes if p.reason == THROTTLED and p.provider == "bedrock"]
    if not throttled:
        api = [p.model_id for p in probes if p.reason == THROTTLED]
        if api:
            return SetupStopped(f"Anthropic's API throttled {', '.join(api)}: a rate limit was reached. "
                                f"Run setup again in a minute.")
        busy = [p.model_id for p in probes if p.reason == OVERLOADED]
        if busy:
            return SetupStopped(f"Anthropic's API is overloaded for everyone right now ({', '.join(busy)}); "
                                f"nothing is wrong with this install. Run setup again in a few minutes.")
        return None
    clients = clients_for("bedrock")
    case = (f"open a free support case of type Account and billing at {SUPPORT_CASE_URL} asking AWS to "
            f"verify the account and apply Bedrock's default quotas, then run setup again")
    try:
        holds = access.quota_holds(clients.bedrock, clients.quotas, throttled)
    except Exception as exc:  # no permission, or a model with no profile; AWS's words are never shown
        return SetupStopped(
            f"Bedrock throttled {', '.join(throttled)}, and whether AWS holds this account's quotas at 0 "
            f"could not be checked ({describe(exc)}; setup needs servicequotas:ListServiceQuotas and "
            f"bedrock:GetInferenceProfile). On a new account a quota held at 0 is likely: {case}.")
    if holds.held:
        return SetupStopped(f"AWS holds this account's Bedrock quotas at 0 ({'; '.join(holds.held)}), so every "
                            f"call is throttled. AWS's API cannot raise them: {case}.")
    if holds.unmatched:
        return SetupStopped(
            f"Bedrock throttled {', '.join(holds.unmatched)}, and setup could not tell whether AWS holds its "
            f"quotas at 0 (none matched by name in Service Quotas). If it keeps happening, check them there; "
            f"on a new account, {case}.")
    return SetupStopped(f"Bedrock throttled {', '.join(throttled)}: its per-minute limit was reached. "
                        f"Run setup again in a minute.")


def seat(provider: str | None, clients_for: ClientsFor, sink: Sink, ask: Ask, say: Say) -> None:
    """Prove the enabled seats; with none, offer the provider's models that work and set one."""
    checked = check_seats(clients_for, sink, say)
    if any(p.ok for _, p in checked):
        return
    if checked:
        if (stop := _stop_for(clients_for, [p for _, p in checked])) is not None:
            others = [f"{s.name} ({s.provider}): {p.reason}" for s, p in checked
                      if p.reason not in (THROTTLED, OVERLOADED, USE_CASE_FORM, NO_CREDIT)]
            if others:  # a wait-it-out stop must not hide a seat that needs replacing
                raise SetupStopped(f"{stop} Also refused: {'; '.join(others)}.")
            raise stop
        raise SetupStopped(
            "Every enabled seat was refused: "
            + "; ".join(f"{s.name} ({s.provider}): {p.reason}" for s, p in checked)
            + ". Switch them off (" + ", ".join(f"sportspicker ai seat disable {s.name}" for s, _ in checked)
            + ") and run setup again: it then offers the models this account can call")
    probes = list_models(provider, clients_for, say)
    working = [p.model_id for p in probes if p.ok]
    if not working:
        raise _stop_for(clients_for, probes) or SetupStopped(
            "this account can call none of the priced Claude models "
            "(each refusal is listed above)")
    model = ask("model", "Model for the seat (one that works, above)")
    if model not in working:
        raise SetupStopped(f"{model} is not one this account can call: {', '.join(working)}")
    name = ask("seat-name", "Seat name (agents name it)")
    samples = _whole(ask, "samples", "How many times each pick is asked (1-9; the confidence is the share that agree)")
    ceiling = _whole(ask, "max-tokens-per-run", "Most tokens one run may spend")
    limit = API_OUTPUT_LIMIT.get(model) if provider == "anthropic" else None
    if limit is not None and ceiling > limit:
        # Each call is capped at the run's ceiling, which this model cannot write in one call.
        raise SetupStopped(f"--max-tokens-per-run: at most {limit} for {model} (its most tokens a call); "
                           f"for a larger run, set the seat with ai seat set --max-tokens")
    sink.set_seat(name, provider, model, samples, ceiling)
    sink.record_check(name, "ok")  # proven by the probe that offered it
    say(f"seat {name}: {model}, asked {samples} times, proven")


def budget(sink: Sink, ask: Ask, say: Say, club: str) -> None:
    if sink.has_cap(club):
        say(f"{club}: has a monthly budget")
        return
    amount = ask("monthly-usd", f"{club}'s monthly AI budget in dollars")
    sink.set_cap(club, amount)
    say(f"{club}: ${amount} a month")


def check_provider(given: str | None, sink: Sink) -> None:
    """Refuse a provider answer setup would otherwise drop unsaid: with seats
    enabled, setup proves those and asks no provider."""
    in_use = sorted({s.provider for s in sink.seats() if s.enabled})
    if given and in_use and given.strip().lower() not in in_use:
        raise SetupStopped(f"--provider {given}: this install's enabled seats are {', '.join(in_use)}, and setup "
                           f"proves those; add a {given} seat with ai seat set --provider {given}, or disable "
                           f"the others first")


def _provider(sink: Sink, ask: Ask) -> tuple[str | None, list[str]]:
    """The provider to set a seat on (None when a seat is enabled already),
    and the providers whose credentials to check."""
    in_use = sorted({s.provider for s in sink.seats() if s.enabled})
    if in_use:
        return None, in_use
    chosen = ask("provider", "Provider: anthropic (Anthropic's API, console.anthropic.com) or bedrock "
                             "(an AWS account cleared for Bedrock)").strip().lower()
    if chosen not in PROVIDERS:
        raise SetupStopped(f"--provider: bedrock or anthropic, not {chosen!r}")
    return chosen, [chosen]


def _once(clients_for: ClientsFor) -> ClientsFor:
    """Each provider's clients built at most once in a pass."""
    built: dict[str, object] = {}

    def get(provider: str):
        if provider not in built:
            built[provider] = clients_for(provider)
        return built[provider]
    return get


def setup(clients_for: ClientsFor, sink: Sink, ask: Ask, say: Say, *, club: str | None) -> None:
    clients_for = _once(clients_for)
    provider, providers = _provider(sink, ask)
    for p in providers:
        credentials(p, clients_for(p), say)
        if p == "bedrock":
            form(clients_for(p), ask, say)
    seat(provider, clients_for, sink, ask, say)
    if club is not None:
        budget(sink, ask, say, club)
