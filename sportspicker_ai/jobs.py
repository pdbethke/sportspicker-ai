# SPDX-License-Identifier: Elastic-2.0
"""
The four jobs an agent does, run end to end without a database.

`run` admits the run through the port, opens its sources, does the job, and
always records what it spent and decided, also when it fails part-way (the
calls made still cost money and count against the club's cap).

- play: for each game the agent has not picked, the agent gathers what it
  wants once (its tools, its sources, its instructions), then the winner is
  decided `seat.samples` times on what it gathered (decide.py). Every pick is
  submitted in one go at the end, by this runner, never by the model; in a
  confidence round the surest pick takes the highest stake still free.
- suggest: the same for one game; the reply names the side and the agreement.
- recap: the agent writes the round's recap; this runner saves it.
- chat: one reply to the member's message, read tools only.

The seat's `max_tokens_per_run` bounds a run: it is checked before each step
and passed to Strands as the remaining total, or to a decision as its budget
(decide.py prices the samples before asking them), and reaching it fails the
run. One call can still go past it, the step's first, as no call's input is
known before it is sent.
"""
from collections.abc import Callable

from .agent import build_agent
from .decide import DecisionFailed, Option, OverBudget, Question, decide
from .ports import AdmitRequest, Port, RecordedDecision, RunOutcome
from .refusals import describe
from .sources import open_sources
from .usage import CallUsage, usage_from_strands

CEILING = "token ceiling reached"


class _CeilingReached(Exception):
    pass


class _Run:
    def __init__(self, spec, port, model, tools):
        self.spec, self.port, self.model, self.tools = spec, port, model, tools
        self.calls: list[CallUsage] = []
        self.decisions: list[RecordedDecision] = []

    def _used(self) -> int:
        return sum(c.input_tokens + c.output_tokens + c.cache_read_tokens + c.cache_write_tokens
                   for c in self.calls)

    def _left(self) -> int:
        left = self.spec.seat.max_tokens_per_run - self._used()
        if left <= 0:
            raise _CeilingReached()
        return left

    async def ask(self, prompt: str) -> str:
        from datetime import datetime, timezone
        left = self._left()
        agent = build_agent(self.spec, self.port, model=self.model, extra_tools=self.tools)
        started = datetime.now(timezone.utc)
        try:
            result = await agent.invoke_async(prompt, limits={"total_tokens": left})
        except Exception as exc:
            # The turns made before the failure were billed: count them.
            spent = dict(agent.event_loop_metrics.accumulated_usage)
            self.calls.append(usage_from_strands(self.spec.seat.provider, self.spec.seat.model_id, spent, started_at=started,
                                                 ended_at=datetime.now(timezone.utc), error=exc))
            raise
        self.calls.append(usage_from_strands(
            self.spec.seat.provider, self.spec.seat.model_id, dict(result.metrics.accumulated_usage),
            started_at=started, ended_at=datetime.now(timezone.utc)))
        if result.stop_reason == "limit_total_tokens":
            raise _CeilingReached()
        return str(result).strip()

    async def decide_game(self, game: dict, gathered: str):
        left = self._left()
        question = Question(id="winner", prompt="Which side wins this game?", options=(
            Option("home", f"{game['home']['name']} (home)"),
            Option("away", f"{game['away']['name']} (away)")))
        try:
            decision = await decide(self.model, question, gathered, seat=self.spec.seat, budget=left)
        except OverBudget as short:
            self.calls.extend(short.calls)
            raise _CeilingReached() from short
        except DecisionFailed as failed:
            self.calls.extend(failed.calls)
            raise
        self.calls.extend(decision.calls)
        self.decisions.append(RecordedDecision(self.spec.period_id, game["match_id"], decision))
        return decision


def _brief(game: dict) -> str:
    line = f" The line: home {game['line']:+g}." if game.get("line") is not None else ""
    return (f"Game {game['match_id']}: {game['away']['name']} (team {game['away']['team_id']}) at "
            f"{game['home']['name']} (team {game['home']['team_id']}), kickoff {game['kickoff']}.{line} "
            "Find out what you need, then say who you think wins and why, briefly.")


async def _play(r: _Run) -> str:
    round_ = await r.port.tool(r.spec.run_id, "round_games", {})
    chosen = []
    for game in [g for g in round_["games"] if not g["picked"] and not g["locked"]]:
        decision = await r.decide_game(game, await r.ask(_brief(game)))
        chosen.append((game, decision))
    stakes = {}
    if round_["format"] == "confidence":
        free = sorted(round_["free_stakes"], reverse=True)
        surest = sorted(chosen, key=lambda gd: -gd[1].confidence)
        stakes = {g["match_id"]: free[i] for i, (g, _) in enumerate(surest) if i < len(free)}
    picks = [{"match_id": g["match_id"], "team_id": g[d.answer]["team_id"],
              "confidence": stakes.get(g["match_id"])} for g, d in chosen]
    if picks:
        await r.port.tool(r.spec.run_id, "submit_picks", {"picks": picks})
    return f"picked {len(picks)} game{'s' if len(picks) != 1 else ''}"


async def _suggest(r: _Run) -> str:
    round_ = await r.port.tool(r.spec.run_id, "round_games", {})
    game = next((g for g in round_["games"] if g["match_id"] == r.spec.match_id), None)
    if game is None:
        raise LookupError("the game is not in this round")
    if game["locked"]:
        return f"{game['away']['name']} at {game['home']['name']} has locked: no suggestion"
    gathered = await r.ask(_brief(game))
    d = await r.decide_game(game, gathered)
    agree = d.samples.count(d.answer)
    return f"{game[d.answer]['name']} ({agree} of {len(d.samples)}): {gathered}"


async def _recap(r: _Run) -> str:
    text = await r.ask("Write this round's recap for the club: who did well, the upsets, "
                       "what to watch next round. A few short paragraphs.")
    await r.port.tool(r.spec.run_id, "save_recap", {"text": text})
    return text


async def _chat(r: _Run) -> str:
    return await r.ask(r.spec.message)


JOBS = {"play": _play, "suggest": _suggest, "recap": _recap, "chat": _chat}


async def run(request: AdmitRequest, port: Port, *, model_factory: Callable, secrets: Callable[[str], str],
              approved_hosts: Callable[[], set[str]] | set, resolve=None) -> RunOutcome:
    spec = await port.admit(request)  # AdmitRefused propagates: no run, nothing to record
    r = _Run(spec, port, None, [])
    notes: list[str] = []
    outcome = RunOutcome(status="failed", reply=None, error="not started", notes=())
    try:
        # Setup inside the try: a run that cannot start is still recorded, failed.
        hosts = approved_hosts() if callable(approved_hosts) else approved_hosts
        r.tools, notes = open_sources(spec.sources, secrets=secrets, approved_hosts=hosts, resolve=resolve)
        r.model = model_factory(spec.seat)
        reply = await JOBS[spec.job](r)
        outcome = RunOutcome(status="done", reply=reply, error=None, notes=tuple(notes))
    except _CeilingReached:
        outcome = RunOutcome(status="failed", reply=None, error=CEILING, notes=tuple(notes))
    except Exception as exc:  # recorded below; our words for it, never a provider's body
        outcome = RunOutcome(status="failed", reply=None, error=describe(exc), notes=tuple(notes))
    finally:
        await port.record(spec.run_id, r.calls, r.decisions, outcome)
    return outcome
