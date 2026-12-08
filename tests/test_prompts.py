"""Prompt golden tests: stored requests of the paper's runs, replayed through the methods."""

import pytest

from clickwise import prompts
from clickwise.data import Sample
from clickwise.engines.base import Response
from clickwise.methods import Pending, Session, get_method
from clickwise.models import get_model
from clickwise.prompts import templates
from conftest import load_fixture

GOLDEN = load_fixture("golden_local.json")


def replay(record):
    """Run the method; compare each request with the stored call and answer it with the stored output."""
    model, method = get_model(record["model"]), get_method(record["method"])
    sample = Sample(image="screenshot.png", **record["sample"])
    stored, responses = list(record["calls"]), {}
    while True:
        try:
            return method(Session(model, sample, responses)), stored
        except Pending as pending:
            request, call = pending.request, stored.pop(0)
            assert request.stage == call["stage"]
            assert request.system == call["system"]
            assert request.turns[-1].text == call["user"]
            assert request.prefill == call["prefill"]
            assert [request.geometry.model_width, request.geometry.model_height] == call["model_size"]
            assert request.max_new_tokens == call["max_new_tokens"]
            responses[request.key(model.name)] = Response(call["output"], label=call["label"], margin=call["margin"])


@pytest.mark.parametrize("record", GOLDEN, ids=[f"{r['model']}:{r['method']}" for r in GOLDEN])
def test_requests_and_decisions_match_the_stored_runs(record):
    decision, unused = replay(record)
    assert not unused
    expected = record["decision"]
    assert decision.kind == expected["decision"]
    assert (list(decision.point) if decision.point else None) == expected["point"]
    assert (list(decision.proposed) if decision.proposed else None) == expected["proposed_point"]
    assert decision.judge == expected["judge"]


def test_api_models_get_an_example_instead_of_a_prefill():
    sample = Sample("s", "Open the File menu.", "screenshot.png", 1920, 1080, "actionable")
    prompt = prompts.render(get_model("claude-haiku-5.5"), True, sample, "judge_click", proposed=(462, 161))
    assert prompt.prefill is None and prompt.system == templates.JUDGE_CLICK_SYSTEM
    assert prompt.user.endswith('Do not include any explanation.\nExample: {"answer": "Yes"} or {"answer": "No"}')
    assert (
        "Proposed click: [462, 161], where x and y are pixel coordinates in the 1920×1080 input image." in prompt.user
    )


def test_slots_add_text_without_changing_the_prompt():
    sample = Sample("s", "Open the File menu.", "screenshot.png", 1920, 1080, "actionable")
    model = get_model("qwen3-vl-8b")
    plain = prompts.render(model, True, sample, "reground", proposed=(960, 540))
    slots = prompts.Slots(
        before="Feedback: a click had no effect.\n\n", after_proposed="Before this, [1, 2] had no effect."
    )
    extended = prompts.render(model, True, sample, "reground", proposed=(960, 540), slots=slots)
    assert (
        extended.user.startswith(slots.before)
        and "\nBefore this, [1, 2] had no effect.\nCheck whether" in extended.user
    )
    assert extended.user.replace(slots.before, "").replace("\n" + slots.after_proposed, "") == plain.user


def test_answer_rule_and_example_list_every_label():
    labels = ("A", "B", "C")
    assert templates.answer_rule(labels) == "Answer A, B, or C. Output only the answer in JSON format."
    assert templates.answer_example(labels) == 'Example: {"answer": "A"}, {"answer": "B"}, or {"answer": "C"}'


def test_review_stages_need_a_proposed_click():
    sample = Sample("s", "Open the File menu.", "screenshot.png", 1920, 1080, "actionable")
    with pytest.raises(ValueError):
        prompts.render(get_model("qwen3-vl-8b"), True, sample, "judge_click")
