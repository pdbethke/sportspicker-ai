# SPDX-License-Identifier: Elastic-2.0
import pytest

from sportspicker_ai.decide import DecisionFailed, Option, OverBudget, Question, decide
from sportspicker_ai.seats import Seat
from tests.stub_model import StubModel

WINNER = Question(id="winner", prompt="Which side wins this game?",
                  options=(Option("home", "Alpha (home)"), Option("away", "Beta (away)")))


#: More tokens than any test here spends. Each stub call costs 110 (100 in, 10 out).
PLENTY = 100_000
CALL = 110


def seat(samples):
    return Seat(name="s", provider="bedrock", model_id="global.anthropic.claude-haiku-5-5",
                samples=samples, max_tokens_per_run=5000, options={})


def answers(*ids):
    return [{"answer": i} for i in ids]


async def test_the_answer_is_the_most_common_and_confidence_the_share():
    d = await decide(StubModel(answers=answers("home", "home", "away", "home", "home")),
                     WINNER, "Alpha 9-1, Beta 2-8", seat=seat(5), budget=PLENTY)
    assert (d.answer, d.confidence, d.tied) == ("home", 0.8, False)
    assert d.samples == ("home", "home", "away", "home", "home")
    assert len(d.calls) == 5 and all(c.input_tokens == 100 for c in d.calls)


async def test_a_tie_goes_to_the_first_option_and_says_so():
    d = await decide(StubModel(answers=answers("away", "home", "away", "home")), WINNER, "", seat=seat(4), budget=PLENTY)
    assert (d.answer, d.confidence, d.tied) == ("home", 0.5, True)


async def test_one_sample_is_certain():
    d = await decide(StubModel(answers=answers("away")), WINNER, "", seat=seat(1), budget=PLENTY)
    assert (d.answer, d.confidence) == ("away", 1.0)


async def test_the_prompt_carries_the_context_and_every_option():
    model = StubModel(answers=answers("home"))
    await decide(model, WINNER, "Alpha 9-1, Beta 2-8", seat=seat(1), budget=PLENTY)
    text = str(model.prompts[0])
    assert "Alpha 9-1, Beta 2-8" in text and "Alpha (home)" in text and "Beta (away)" in text


async def test_an_answer_off_the_list_fails_the_decision_with_the_calls_made():
    with pytest.raises(DecisionFailed) as caught:
        await decide(StubModel(answers=[{"answer": "home"}, {"answer": "draw"}]), WINNER, "", seat=seat(2), budget=PLENTY)
    assert "one of home, away" in str(caught.value)
    assert len(caught.value.calls) == 2


async def test_a_provider_error_fails_the_decision_with_the_calls_made():
    with pytest.raises(DecisionFailed) as caught:
        await decide(StubModel(answers=[{"answer": "home"}, RuntimeError("boom")]), WINNER, "", seat=seat(2), budget=PLENTY)
    assert [c.error for c in caught.value.calls] == [None, "RuntimeError"]


async def test_the_other_samples_run_only_if_what_is_left_covers_them():
    # The first sample prices the rest: the same input each time, and one
    # option id out. 3 samples on 2.5 calls' worth: one is asked, then none.
    model = StubModel(answers=answers("home", "home", "home"))
    with pytest.raises(OverBudget) as caught:
        await decide(model, WINNER, "", seat=seat(3), budget=CALL * 5 // 2)
    assert len(model.prompts) == 1
    assert len(caught.value.calls) == 1  # the call made is still a cost
    assert "2 more samples" in str(caught.value)


async def test_every_sample_runs_when_the_budget_covers_them_exactly():
    model = StubModel(answers=answers("home", "away", "home"))
    d = await decide(model, WINNER, "", seat=seat(3), budget=CALL * 3)
    assert len(d.calls) == 3 and d.answer == "home"


async def test_no_budget_asks_nothing():
    model = StubModel(answers=answers("home"))
    with pytest.raises(OverBudget):
        await decide(model, WINNER, "", seat=seat(1), budget=0)
    assert model.prompts == []


async def test_a_first_sample_that_fails_spends_no_more():
    model = StubModel(answers=[RuntimeError("boom"), {"answer": "home"}, {"answer": "home"}])
    with pytest.raises(DecisionFailed) as caught:
        await decide(model, WINNER, "", seat=seat(3), budget=PLENTY)
    assert len(model.prompts) == 1 and len(caught.value.calls) == 1


@pytest.mark.parametrize("options", [
    (Option("home", "A"),),
    (Option("home", "A"), Option("home", "B")),
    tuple(Option(f"o{i}", str(i)) for i in range(27)),
])
def test_a_question_needs_two_to_26_distinct_options(options):
    with pytest.raises(ValueError, match="options"):
        Question(id="q", prompt="?", options=options)
