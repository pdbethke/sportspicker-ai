# SPDX-License-Identifier: Elastic-2.0
import pytest

from sportspicker_ai.jobs import run
from sportspicker_ai.ports import AdmitRefused, AdmitRequest, AgentSpec, SourceSpec
from sportspicker_ai.seats import Seat
from tests.stub_model import StubModel

SEAT = Seat(name="s", provider="bedrock", model_id="global.anthropic.claude-haiku-5-5",
            samples=3, max_tokens_per_run=50_000, options={})


def game(match_id, picked=False):
    return {"match_id": match_id, "kickoff": "2030-01-01T18:00:00+00:00", "picked": picked, "line": None,
            "home": {"team_id": match_id * 10 + 1, "name": f"Home{match_id}"},
            "away": {"team_id": match_id * 10 + 2, "name": f"Away{match_id}"}}


class FakePort:
    def __init__(self, job="play", *, games=(), fmt="straight", free_stakes=(), match_id=None,
                 message=None, sources=(), refuse=None):
        self.games, self.fmt, self.free_stakes, self.refuse = list(games), fmt, list(free_stakes), refuse
        self.spec = AgentSpec(run_id="r1", agent_id=1, club_id=2, membership_id=3, name="Cautious",
                              instructions="Pick carefully.", seat=SEAT, tools=("team_form",),
                              sources=tuple(sources), job=job, period_id=4, match_id=match_id,
                              message=message)
        self.tool_calls, self.records = [], []

    async def admit(self, request):
        if self.refuse:
            raise AdmitRefused(*self.refuse)
        return self.spec

    async def tool(self, run_id, name, args):
        self.tool_calls.append((name, args))
        if name == "round_games":
            return {"format": self.fmt, "free_stakes": self.free_stakes, "games": self.games}
        return {"ok": True}

    async def record(self, run_id, calls, decisions, outcome):
        self.records.append((calls, decisions, outcome))

    async def due(self, within):
        return []


def request(job="play", **kw):
    return AdmitRequest(job=job, agent_slug="cautious", club_id=2, bearer=None, run_id="r1",
                        period_id=4, match_id=kw.get("match_id"), message=kw.get("message"))


def no_secrets(name):
    raise AssertionError("no source, no secret")


def gather(text="Home looks stronger."):
    return ("text", text)


async def test_play_gathers_once_per_unpicked_game_then_submits_every_pick_at_once():
    port = FakePort(games=[game(1), game(2, picked=True), game(3)])
    model = StubModel(replies=[gather(), gather()],
                      answers=[{"answer": "home"}] * 3 + [{"answer": "away"}] * 3)
    outcome = await run(request(), port, model_factory=lambda seat: model, secrets=no_secrets,
                        approved_hosts=set)
    assert outcome.status == "done"
    submits = [a for n, a in port.tool_calls if n == "submit_picks"]
    assert submits == [{"picks": [{"match_id": 1, "team_id": 11, "confidence": None},
                                  {"match_id": 3, "team_id": 32, "confidence": None}]}]
    (calls, decisions, _), = port.records
    assert [d.match_id for d in decisions] == [1, 3]
    assert len(calls) == 2 + 6  # two gatherings, three samples per game


async def test_a_confidence_round_stakes_the_surest_pick_highest():
    port = FakePort(fmt="confidence", free_stakes=[1, 2, 4], games=[game(1), game(2), game(3)])
    model = StubModel(replies=[gather()] * 3, answers=(
        [{"answer": "home"}, {"answer": "away"}, {"answer": "away"}]      # game 1: away 2/3
        + [{"answer": "home"}] * 3                                        # game 2: home 3/3
        + [{"answer": "home"}, {"answer": "home"}, {"answer": "away"}]))  # game 3: home 2/3
    await run(request(), port, model_factory=lambda seat: model, secrets=no_secrets, approved_hosts=set)
    picks = {p["match_id"]: p["confidence"] for n, a in port.tool_calls if n == "submit_picks" for p in a["picks"]}
    assert picks[2] == 4 and sorted(picks.values()) == [1, 2, 4]


async def test_the_model_never_holds_a_write_tool():
    port = FakePort(games=[game(1)])
    model = StubModel(replies=[gather()], answers=[{"answer": "home"}] * 3)
    await run(request(), port, model_factory=lambda seat: model, secrets=no_secrets, approved_hosts=set)
    offered = str(model.prompts)  # Strands sends the tool list with the first message
    assert "submit_picks" not in offered and "save_recap" not in offered


async def test_a_failure_mid_run_still_records_the_calls_made():
    port = FakePort(games=[game(1), game(2)])
    model = StubModel(replies=[gather(), RuntimeError("throttled: secret body")],
                      answers=[{"answer": "home"}] * 3)
    outcome = await run(request(), port, model_factory=lambda seat: model, secrets=no_secrets,
                        approved_hosts=set)
    assert outcome.status == "failed" and outcome.error == "RuntimeError"
    (calls, decisions, recorded), = port.records
    assert recorded == outcome and len(decisions) == 1 and len(calls) >= 4
    assert "secret body" not in str(port.records)
    assert not [n for n, _ in port.tool_calls if n == "submit_picks"]


async def test_a_refused_admission_records_nothing_and_says_why():
    port = FakePort(refuse=("over_budget", "this club's AI budget for November 2030 is spent"))
    with pytest.raises(AdmitRefused, match="budget"):
        await run(request(), port, model_factory=lambda seat: StubModel(), secrets=no_secrets,
                  approved_hosts=set)
    assert port.records == []


async def test_suggest_answers_with_the_team_and_the_agreement():
    port = FakePort("suggest", games=[game(1)], match_id=1)
    model = StubModel(replies=[gather("Home has won nine straight.")], answers=[{"answer": "away"}] * 2 + [{"answer": "home"}])
    outcome = await run(request("suggest", match_id=1), port, model_factory=lambda seat: model,
                        secrets=no_secrets, approved_hosts=set)
    assert outcome.reply.startswith("Away1 (2 of 3)") and "nine straight" in outcome.reply
    assert not [n for n, _ in port.tool_calls if n == "submit_picks"]


async def test_recap_saves_the_agent_s_text_for_the_club():
    port = FakePort("recap")
    model = StubModel(replies=[("text", "What a round.")])
    outcome = await run(request("recap"), port, model_factory=lambda seat: model, secrets=no_secrets,
                        approved_hosts=set)
    assert ("save_recap", {"text": "What a round."}) in port.tool_calls and outcome.reply == "What a round."


async def test_chat_answers_the_message():
    port = FakePort("chat", message="Who wins Sunday?")
    model = StubModel(replies=[("text", "Home, probably.")])
    outcome = await run(request("chat", message="Who wins Sunday?"), port, model_factory=lambda seat: model,
                        secrets=no_secrets, approved_hosts=set)
    assert outcome.reply == "Home, probably." and "Who wins Sunday?" in str(model.prompts)


async def test_a_refused_source_is_skipped_with_its_reason_and_the_run_goes_on():
    src = SourceSpec(slug="odds", url="https://odds.example.com/mcp", secret_ref="ODDS_KEY", header_name="X-Key")
    port = FakePort("chat", message="hi", sources=[src])
    model = StubModel(replies=[("text", "hello")])
    outcome = await run(request("chat", message="hi"), port, model_factory=lambda seat: model,
                        secrets=lambda name: "s3cret", approved_hosts=set)
    assert outcome.status == "done" and outcome.notes == ("source odds skipped: host not approved",)
    assert "s3cret" not in str(port.records)


async def test_the_run_stops_at_the_seat_s_token_ceiling():
    port = FakePort(games=[game(1), game(2)])
    tight = Seat(name="s", provider="bedrock", model_id=SEAT.model_id, samples=1, max_tokens_per_run=200, options={})
    port.spec = AgentSpec(**{**port.spec.__dict__, "seat": tight})
    model = StubModel(replies=[gather(), gather()], answers=[{"answer": "home"}] * 2)
    outcome = await run(request(), port, model_factory=lambda seat: model, secrets=no_secrets, approved_hosts=set)
    assert outcome.status == "failed" and outcome.error == "token ceiling reached"
