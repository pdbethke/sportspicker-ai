# SPDX-License-Identifier: Elastic-2.0
import pytest

from sportspicker_ai.agent import build_agent
from sportspicker_ai.ports import AgentSpec
from sportspicker_ai.seats import Seat
from sportspicker_ai.tools import JOBS, TOOLS, port_tools
from tests.stub_model import StubModel

SEAT = Seat(name="s", provider="bedrock", model_id="global.anthropic.claude-haiku-5-5",
            samples=1, max_tokens_per_run=5000, options={})


class FakePort:
    def __init__(self):
        self.calls = []

    async def tool(self, run_id, name, args):
        self.calls.append((run_id, name, args))
        return {"ok": True, "name": name}


def spec(job, tools):
    return AgentSpec(run_id="r1", agent_id=1, club_id=2, membership_id=3, name="Cautious",
                     instructions="Pick carefully.", seat=SEAT, tools=tuple(tools), sources=(),
                     job=job, period_id=4, match_id=None, message=None)


def test_the_vocabulary_is_pinned():
    assert set(TOOLS) == {"round_games", "team_form", "standings", "club_picks_revealed", "line",
                          "submit_picks", "save_recap"}
    assert JOBS == ("play", "suggest", "recap", "chat")
    assert TOOLS["submit_picks"].jobs == {"play"} and TOOLS["save_recap"].jobs == {"recap"}
    assert all(not t.writes for n, t in TOOLS.items() if n not in ("submit_picks", "save_recap"))


def test_a_tool_the_job_does_not_allow_is_left_off():
    tools = port_tools(spec("chat", ["team_form", "submit_picks", "save_recap"]), FakePort())
    assert [t.tool_name for t in tools] == ["team_form"]


async def test_a_tool_call_goes_to_the_port_with_checked_arguments():
    port = FakePort()
    (tool,) = port_tools(spec("suggest", ["team_form"]), port)
    result = await tool._tool_func({"toolUseId": "u1", "input": {"team_id": 7}})
    assert port.calls == [("r1", "team_form", {"team_id": 7})]
    assert result["status"] == "success" and result["content"][0]["json"] == {"ok": True, "name": "team_form"}


async def test_bad_arguments_never_reach_the_port():
    port = FakePort()
    (tool,) = port_tools(spec("suggest", ["team_form"]), port)
    result = await tool._tool_func({"toolUseId": "u1", "input": {"team_id": "seven", "extra": 1}})
    assert result["status"] == "error" and port.calls == []


async def test_a_port_refusal_reaches_the_model_as_an_error_not_a_crash():
    class Refusing(FakePort):
        async def tool(self, run_id, name, args):
            raise PermissionError("not_yours: that team is in another club's contest")
    (tool,) = port_tools(spec("play", ["team_form"]), Refusing())
    result = await tool._tool_func({"toolUseId": "u1", "input": {"team_id": 2}})
    assert result["status"] == "error" and "not_yours" in result["content"][0]["text"]


def test_write_tools_are_never_handed_to_the_model():
    names = [t.tool_name for t in port_tools(spec("play", ["submit_picks", "team_form"]), FakePort())]
    assert names == ["team_form"]
    assert port_tools(spec("recap", ["save_recap"]), FakePort()) == []


def test_the_agent_takes_the_instructions_and_only_allowed_tools_and_needs_a_model():
    with pytest.raises(TypeError):
        build_agent(spec("chat", ["team_form"]), FakePort())
    agent = build_agent(spec("chat", ["team_form", "submit_picks"]), FakePort(), model=StubModel(), extra_tools=[])
    assert agent.system_prompt == "Pick carefully."
    assert agent.tool_names == ["team_form"]
