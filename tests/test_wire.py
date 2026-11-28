# SPDX-License-Identifier: Elastic-2.0
import json
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from sportspicker_ai import wire
from sportspicker_ai.decide import Decision
from sportspicker_ai.ports import AdmitRequest, AgentSpec, DueRun, RecordedDecision, RunOutcome, SourceSpec
from sportspicker_ai.seats import Seat
from sportspicker_ai.usage import CallUsage

T = datetime(2030, 1, 1, tzinfo=timezone.utc)
SEAT = Seat(name="s", provider="bedrock", model_id="global.anthropic.claude-haiku-5-5", samples=3,
            max_tokens_per_run=5000, options={"temperature": 0.2})
CALL = CallUsage(model_id=SEAT.model_id, input_tokens=1, output_tokens=2, cache_read_tokens=3, cache_write_tokens=4,
                 cost_usd=Decimal("0.0001"), started_at=T, ended_at=T, error=None)


@pytest.mark.parametrize("value", [
    AdmitRequest(job="suggest", agent_slug="a", club_id=2, bearer=None, run_id="r", period_id=4, match_id=7, message=None),
    AgentSpec(run_id="r", agent_id=1, club_id=2, membership_id=None, name="A", instructions="i", seat=SEAT,
              tools=("team_form",), sources=(SourceSpec(slug="o", url="https://o.example.com", secret_ref="K",
                                                         header_name="X-Key"),),
              job="play", period_id=4, match_id=None, message=None),
    RunOutcome(status="failed", reply=None, error="RuntimeError", notes=("n",)),
    RecordedDecision(period_id=4, match_id=7, decision=Decision(question_id="winner", answer="home", confidence=2 / 3,
                                                                tied=False, samples=("home", "home", "away"), calls=(CALL,))),
    DueRun(agent_slug="a", club_id=2, period_id=4),
    CALL,
])
def test_every_message_survives_json(value):
    assert wire.load(type(value), json.loads(json.dumps(wire.dump(value)))) == value


def test_a_bearer_never_appears_in_the_dumped_request():
    req = AdmitRequest(job="chat", agent_slug="a", club_id=2, bearer="secret-token", run_id="r", period_id=None,
                       match_id=None, message="hi")
    assert "secret-token" not in json.dumps(wire.dump(req))


def test_a_message_of_the_wrong_shape_is_refused_by_name():
    with pytest.raises(ValueError, match="AdmitRequest"):
        wire.load(AdmitRequest, {"job": "chat"})


def test_every_refusal_code_has_a_status():
    from sportspicker_ai.ports import REFUSAL_STATUS
    assert set(REFUSAL_STATUS) == {"ai_not_set_up", "agent_not_found", "not_found", "agent_disabled", "seat_disabled",
                                   "not_assigned", "not_granted", "not_signed_in", "no_cap", "over_budget",
                                   "bad_request", "not_playable"}
