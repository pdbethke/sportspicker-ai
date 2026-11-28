# SPDX-License-Identifier: Elastic-2.0
"""
SportsPicker's tools, as an agent sees them.

Each tool here is a name, a description the model reads, and the arguments
it takes. None of them does anything itself: calling one sends its checked
arguments through the port, and the database side decides what the agent
may see or change. Two tools write, each in one job: `submit_picks` (play)
and `save_recap` (recap). The model is never handed either: the job runner
calls them with what the run decided, so nothing a source says can make the
agent write.
"""
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, ValidationError

from .ports import AgentSpec, Port

JOBS = ("play", "suggest", "recap", "chat")
_ALL = frozenset(JOBS)


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class NoArgs(_Args):
    pass


class TeamArgs(_Args):
    team_id: int


class MatchArgs(_Args):
    match_id: int


class Pick(_Args):
    match_id: int
    team_id: int
    #: The stake in a confidence contest; None otherwise.
    confidence: int | None


class PicksArgs(_Args):
    picks: list[Pick]


class RecapArgs(_Args):
    text: str


@dataclass(frozen=True)
class ToolDef:
    name: str
    description: str
    params: type[BaseModel]
    writes: bool
    jobs: frozenset[str]


TOOLS: dict[str, ToolDef] = {t.name: t for t in (
    ToolDef("round_games", "The games of this round: teams, kickoff, the line if any, "
            "and which ones you have not picked yet.", NoArgs, False, _ALL),
    ToolDef("team_form", "A team's wins and losses this season before this round.", TeamArgs, False, _ALL),
    ToolDef("standings", "The contest's table as it stands.", NoArgs, False, _ALL),
    ToolDef("club_picks_revealed", "What the club picked on a game, once the game is locked.",
            MatchArgs, False, _ALL),
    ToolDef("line", "The line on a game in this round, if the contest is played against the spread.",
            MatchArgs, False, _ALL),
    ToolDef("submit_picks", "Submit your picks for this round.", PicksArgs, True, frozenset({"play"})),
    ToolDef("save_recap", "Save the round's recap for the club.", RecapArgs, True, frozenset({"recap"})),
)}


def allowed(spec: AgentSpec) -> list[ToolDef]:
    """The read tools the agent has and its job allows, in vocabulary order.
    Every read tool is about a round, so a run without one (a chat) gets none
    rather than tools that could only fail."""
    if spec.period_id is None:
        return []
    return [t for name, t in TOOLS.items()
            if name in spec.tools and spec.job in t.jobs and not t.writes]


def _tool_spec(tool: ToolDef) -> dict:
    return {"name": tool.name, "description": tool.description,
            "inputSchema": {"json": tool.params.model_json_schema()}}


def port_tools(spec: AgentSpec, port: Port) -> list:
    """Strands tools whose bodies call the port."""
    from strands.tools.tools import PythonAgentTool

    def bind(tool: ToolDef):
        async def call(tool_use, **_state):
            use_id = tool_use["toolUseId"]
            try:
                args = tool.params.model_validate(tool_use.get("input") or {}).model_dump()
            except ValidationError as exc:
                return {"toolUseId": use_id, "status": "error",
                        "content": [{"text": f"bad arguments for {tool.name}: {exc.errors(include_url=False)}"}]}
            try:
                result = await port.tool(spec.run_id, tool.name, args)
            except Exception as exc:  # a refusal goes back to the model; the run carries on
                return {"toolUseId": use_id, "status": "error", "content": [{"text": str(exc)}]}
            return {"toolUseId": use_id, "status": "success", "content": [{"json": result}]}
        return PythonAgentTool(tool.name, _tool_spec(tool), call)

    return [bind(t) for t in allowed(spec)]
