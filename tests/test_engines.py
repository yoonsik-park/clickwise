"""Engines on CPU: chat messages, sampling parameters, label reading, API requests against recorded calls."""

import math
from pathlib import Path

import pytest

from clickwise.data import Sample
from clickwise.engines.api import APIEngine, image_id
from clickwise.engines.base import Request, Turn
from clickwise.engines.chat import chat_messages
from clickwise.engines.labels import decide_label, margin, side_logprobs
from clickwise.engines.transports import PROVIDERS, Replay, ReplayMiss, materialize, placeholder
from clickwise.engines.vllm import engine_options, sampling
from clickwise.geometry import Geometry
from clickwise.methods import Pending, Session, get_method
from clickwise.models import get_model
from conftest import load_fixture, write_png

GEOMETRY = Geometry(1920, 1080, 1920, 1088)


def request(**fields):
    base = dict(
        sample_id="s",
        stage="ground",
        image=Path("screenshot.png"),
        geometry=GEOMETRY,
        system=None,
        turns=(Turn("user", "Where?"),),
    )
    return Request(**(base | fields))


def test_chat_messages_put_the_image_first_and_keep_earlier_answers_as_text():
    turns = (Turn("user", "Reason."), Turn("assistant", "1. Visible."), Turn("user", "Now answer."))
    messages = chat_messages(request(system="System.", turns=turns), "IMAGE", {"max_pixels": 100})
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1]["content"] == [
        {"type": "image", "image": "IMAGE", "max_pixels": 100},
        {"type": "text", "text": "Reason."},
    ]
    assert messages[2]["reasoning_content"] == "" and messages[3]["content"] == [
        {"type": "text", "text": "Now answer."}
    ]
    assert chat_messages(request(), "IMAGE")[0]["role"] == "user"


def test_sampling_is_greedy_and_a_judgment_reads_one_token():
    ground = sampling(request(stop=("</tool_call>",)), [151645, 151643])
    assert (ground["temperature"], ground["seed"], ground["repetition_penalty"], ground["max_tokens"]) == (
        0.0,
        0,
        1.0,
        256,
    )
    assert ground["stop_token_ids"] == [151645, 151643] and ground["stop"] == ["</tool_call>"]
    judge = sampling(request(labels=("Yes", "No"), prefill='{"answer":"', max_new_tokens=32), [151645])
    assert (judge["max_tokens"], judge["logprobs"], judge["temperature"]) == (1, 200, 0.0)


def test_engine_options_come_from_the_model_config():
    options = engine_options(get_model("jedi-7b"))
    assert (
        options["mm_processor_kwargs"] == {"max_pixels": 2116800, "use_fast": False}
        and options["tokenizer_mode"] == "slow"
    )
    assert engine_options(get_model("holo4-27b"))["tensor_parallel_size"] == 4


def test_label_variants_are_summed_and_ties_go_to_the_smaller_token():
    logprobs = {1: math.log(0.30), 2: math.log(0.25), 3: math.log(0.40), 9: math.log(0.01)}
    lower, upper, exact = side_logprobs(logprobs, {"Yes": [1, 2], "No": [3, 4]}, floor=math.log(0.01))
    assert not exact and math.isclose(math.exp(lower["Yes"]), 0.55) and math.isclose(math.exp(upper["No"]), 0.41)
    assert decide_label(lower, {"Yes": 1, "No": 3}) == "Yes"
    assert math.isclose(margin(lower), math.log(0.55 / 0.40))
    assert decide_label({"Yes": -1.0, "No": -1.0}, {"Yes": 9454, "No": 2753}) == "No"


def test_materialize_swaps_the_placeholder_for_base64():
    payload = {
        "messages": [
            {"content": [{"data": placeholder("abc")}, {"url": "data:image/png;base64," + placeholder("abc")}]}
        ]
    }
    out = materialize(payload, "abc", b"\x00\x01")
    assert out["messages"][0]["content"][0]["data"] == "AAE=" and out["messages"][0]["content"][1]["url"].endswith(
        ",AAE="
    )


RECORDED = load_fixture("golden_api.json")


@pytest.mark.parametrize("record", RECORDED, ids=[f"{r['model']}:{r['method']}" for r in RECORDED])
def test_api_requests_equal_the_recorded_requests(record, tmp_path):
    model, method = get_model(record["model"]), get_method(record["method"])
    sample = Sample(image=write_png(tmp_path / "screen.png"), **record["sample"])
    provider = PROVIDERS[model.spec.api["provider"]]()
    transport = Replay(provider, [(c["request"], c["message"]) for c in record["calls"]])
    engine, responses, decision = APIEngine(model, transport=transport), {}, None
    while decision is None:
        try:
            decision = method(Session(model, sample, responses))
        except Pending as pending:
            (responses[pending.request.key(model.name)],) = engine.generate([pending.request])
    assert transport.served == len(record["calls"]) and transport.network_calls == 0
    expected = record["decision"]
    assert (decision.kind, decision.judge) == (expected["decision"], expected["judge"])
    assert (list(decision.point) if decision.point else None) == expected["point"]


def test_replay_refuses_an_unrecorded_request(tmp_path):
    record = RECORDED[0]
    model = get_model(record["model"])
    transport = Replay(PROVIDERS[model.spec.api["provider"]](), [])
    sample = Sample(image=write_png(tmp_path / "screen.png"), **record["sample"])
    with pytest.raises(Pending) as pending:
        get_method(record["method"])(Session(model, sample, {}))
    with pytest.raises(ReplayMiss):
        APIEngine(model, transport=transport).generate([pending.value.request])


def test_image_id_marks_resized_and_converted_images(tmp_path):
    png = write_png(tmp_path / "a.png")
    assert image_id(request(image=png, image_id="abc", geometry=Geometry(10, 10, 10, 10))) == "abc"
    assert image_id(request(image=png, image_id="abc", geometry=Geometry(4000, 3000, 2576, 1932))) == "abc@2576x1932"
    jpeg = tmp_path / "b.jpg"
    jpeg.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 16)
    assert image_id(request(image=jpeg, image_id="abc", geometry=Geometry(10, 10, 10, 10))) == "abc@png"


def test_side_log_probabilities_survive_values_below_the_exponent_range():
    lower, upper, exact = side_logprobs({1: -0.001, 2: -10.0, 3: -800.0, 4: -810.0}, {"Yes": [1, 2], "No": [3, 4]})
    assert exact and math.isclose(lower["No"], -800.0 + math.log1p(math.exp(-10.0))) and upper == lower
    assert math.isfinite(margin(lower)) and decide_label(lower, {"Yes": 1, "No": 3}) == "Yes"
    tiny = {1: -750.0, 2: -760.0, 3: -770.0, 4: -780.0}
    lower, _, _ = side_logprobs(tiny, {"Yes": [1, 2], "No": [3, 4]})
    assert decide_label(lower, {"Yes": 9454, "No": 2753}) == "Yes" and math.isclose(margin(lower), 20.0, abs_tol=1e-3)
    lower, upper, exact = side_logprobs({1: -1.0}, {"Yes": [1], "No": [2]}, floor=-5.0)
    assert not exact and lower == {"Yes": -1.0, "No": float("-inf")} and upper["No"] == -5.0


def test_transformers_engine_loads_the_checkpoint_of_the_hf_section_and_model_path_wins():
    from clickwise.engines.chat import resolve_checkpoint
    from clickwise.engines.hf import weights_checkpoint

    internvl, qwen = get_model("internvl3.5-8b").spec, get_model("qwen3-vl-8b").spec
    assert weights_checkpoint(internvl) == (
        internvl.vllm["processor_checkpoint"],
        internvl.vllm["processor_revision"],
    )
    assert weights_checkpoint(qwen) == (qwen.checkpoint, qwen.revision)
    assert resolve_checkpoint(*weights_checkpoint(internvl), "/local/InternVL3_5-8B-HF") == "/local/InternVL3_5-8B-HF"
    with pytest.raises(ValueError, match="no local checkpoint"):
        weights_checkpoint(get_model("claude-haiku-5.5").spec)


def test_transformers_engine_renders_and_loads_from_one_folder_without_other_downloads(monkeypatch):
    import sys
    import types

    from clickwise.engines.chat import ChatRenderer
    from clickwise.engines.hf import weights_checkpoint

    downloads, processors = [], []
    hub = types.SimpleNamespace(snapshot_download=lambda name, revision=None: downloads.append(name) or f"/hub/{name}")
    processor = types.SimpleNamespace(tokenizer=None)
    auto = types.SimpleNamespace(from_pretrained=lambda path, **kwargs: processors.append(path) or processor)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoProcessor=auto))
    model = get_model("internvl3.5-8b")
    local = ChatRenderer(model, "/local/InternVL3_5-8B-HF", checkpoint=weights_checkpoint(model.spec))
    assert (local.weights_path, local.processor_path, downloads) == ("/local/InternVL3_5-8B-HF",) * 2 + ([],)
    hub_only = ChatRenderer(model, checkpoint=weights_checkpoint(model.spec))
    assert (
        downloads == ["OpenGVLab/InternVL3_5-8B-HF"] and hub_only.processor_path == "/hub/OpenGVLab/InternVL3_5-8B-HF"
    )
    vllm_side = ChatRenderer(model, "/local/InternVL3_5-8B")
    assert (
        vllm_side.weights_path == "/local/InternVL3_5-8B"
        and vllm_side.processor_path == "/hub/OpenGVLab/InternVL3_5-8B-HF"
    )
    assert processors == ["/local/InternVL3_5-8B-HF"] + ["/hub/OpenGVLab/InternVL3_5-8B-HF"] * 2
