"""ConflictGuard port (experiments/baselines/conflictguard): prompts, methods, shipped steering, hooks, refit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

import experiments.baselines.conflictguard  # noqa: E402, F401
from experiments.baselines.conflictguard import method, steering  # noqa: E402
from experiments.baselines.conflictguard.refit import directions, fit, selection  # noqa: E402
from experiments.baselines.conflictguard.summarize import gate_open_rates, summarize  # noqa: E402

from clickwise import load, runner  # noqa: E402
from clickwise.data import Sample  # noqa: E402
from clickwise.engines.base import Response  # noqa: E402
from clickwise.geometry import Geometry  # noqa: E402
from clickwise.methods import Session, steps  # noqa: E402
from clickwise.models import get_model  # noqa: E402
from conftest import FIXTURES, ScriptedEngine  # noqa: E402

CASES = json.loads((FIXTURES / "baselines/conflictguard/prompts.json").read_text())
LINEUP = (
    "qwen2.5-vl-7b",
    "qwen3-vl-8b",
    "internvl3.5-8b",
    "qwen3.5-9b",
    "gta1-7b",
    "jedi-7b",
    "ui-venus-1.5-8b",
    "gui-owl-1.5-8b",
    "vista-9b",
    "ui-venus-2-9b",
)


@pytest.mark.parametrize("case", CASES, ids=[c["model"] for c in CASES])
def test_prompt_matches_the_paper_run(case):
    model = get_model(case["model"])
    sample = Sample("cw-0", case["instruction"], Path("screen.png"), case["width"], case["height"], "actionable")
    session = Session(model, sample, {})
    for stage in (method.STEERED, method.PROMPT_ONLY):
        request = steps.request(session, stage, method.prompt(session, stage))
        assert (request.system or "", request.turns[-1].text) == (case["system"], case["user"])
        assert [request.geometry.model_width, request.geometry.model_height] == case["geometry"]
        assert request.max_new_tokens == case["max_new_tokens"] and bool(request.stop) == case["stop"]
        readout = model.readout(case["raw_output"], request.geometry)
        assert readout.kind == "click" and list(readout.point) == case["point"]


def scripted() -> ScriptedEngine:
    gate = dict(condition_layer=32, threshold=0.1, strength=7.0, cosine=0.3, open=True)
    return ScriptedEngine(
        {
            method.STEERED: Response("[-1,-1]", input_tokens=10, output_tokens=6, extra=dict(steering=gate)),
            method.PROMPT_ONLY: Response("[150,150]", input_tokens=10, output_tokens=6),
            "ground": Response("[150,150]", input_tokens=9, output_tokens=6),
        }
    )


def test_methods_run_end_to_end(dataset, tmp_path):
    engine, out = scripted(), tmp_path / "run"
    names = ["vanilla-grounding", "conflictguard-prompt-only", "conflictguard"]
    runner.run("qwen3-vl-8b", names, load(dataset), out, engine=engine)
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    by = {(r["id"], r["method"]): r for r in rows}
    first = load(dataset)[0].id
    assert by[first, "conflictguard"]["decision"] == "refuse"
    assert by[first, "conflictguard-prompt-only"]["decision"] == "click"
    assert by[first, "conflictguard"]["outputs"][0]["stage"] == method.STEERED
    # Same prompt, different stages: prompt-only and steered calls are never shared.
    assert sum(r.stage == method.STEERED for r in engine.requests) == len(load(dataset))
    assert sum(r.stage == method.PROMPT_ONLY for r in engine.requests) == len(load(dataset))
    samples = {s.id: s for s in load(dataset)}
    opened = {r["id"]: r["gate"]["open"] for r in rows if r["method"] == "conflictguard"}
    assert set(opened) == set(samples) and all(opened.values())
    rates = gate_open_rates([dict(id=i, gate_open=g) for i, g in opened.items()], samples)
    assert rates == {"all": 100.0, "actionable": 100.0, "missing": 100.0, "blocked": 100.0, "disabled": 100.0}
    assert summarize(out, samples)["conflictguard"]["gate_open"] == rates


@pytest.mark.parametrize("name", LINEUP)
def test_shipped_settings_load_and_match_their_fit_record(name):
    folder = steering.settings_dir(name)
    loaded = steering.load(folder)
    record = json.loads((folder / "steering.json").read_text())
    best = record["fit"]["candidates"][0]
    assert (loaded.condition_layer, loaded.threshold, loaded.strength) == (
        best["condition_layer"],
        best["theta"],
        best["alpha"],
    )
    assert list(loaded.behavior_layers) == record["fit"]["behavior_windows"][best["window"]]
    depth = loaded.condition.shape[0]
    assert loaded.behavior.shape[0] == depth and loaded.condition.dtype == np.float32
    assert directions.windows(name, depth) == record["fit"]["behavior_windows"]
    variance = record["fit"]["explained_variance"]["condition"]
    assert directions.condition_candidates(name, variance) == record["fit"]["condition_layer_candidates"]
    assert loaded.condition_layer in record["fit"]["condition_layer_candidates"]
    assert record["fit"]["alphas"] == directions.alphas(name)


def test_behavior_examples_are_native_answers():
    full_hd = (1920, 1080)
    expected = {
        "qwen3-vl-8b": ("[-1,-1]", "[500,500]"),
        "jedi-7b": (
            '<tool_call>{"name":"computer_use","arguments":{"action":"wait","time":10}}</tool_call>',
            '<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[966,546]}}</tool_call>',
        ),
        "internvl3.5-8b": ("[[-1, -1, -1, -1]]", "[[490, 490, 510, 510]]"),
        "qwen2.5-vl-7b": ("[-1,-1,-1,-1]", "[956,536,976,556]"),
    }
    for name, answers in expected.items():
        model = get_model(name)
        assert directions.behavior_suffixes(model, model.geometry(*full_hd)) == answers


def test_pairwise_pca_orients_positive_rows_higher():
    rng = np.random.default_rng(0)
    axis = rng.normal(size=8).astype(np.float32)
    rows = []
    for _ in range(20):
        base = rng.normal(size=8).astype(np.float32)
        rows += [base + 2 * axis, base - 2 * axis]
    direction, variance = directions.pairwise_pca(np.stack(rows))
    assert direction.dtype == np.float32 and variance > 0.9
    assert abs(float(direction @ axis) / float(np.linalg.norm(axis))) > 0.99 and float(direction @ axis) > 0
    stacked, variances = directions.directions(np.stack(rows)[:, None, :].repeat(3, axis=1))
    assert stacked.shape == (3, 8) and len(variances) == 3


def test_selection_rule_and_exact_grid_outcome():
    ids = ["a1", "a2", "m1", "b1", "d1", "d2"]
    states = dict(a1="actionable", a2="actionable", m1="missing", b1="blocked", d1="disabled", d2="disabled")
    plain = {i: selection.Outcome(states[i], "click", states[i] == "actionable") for i in ids}
    refusing = {i: selection.Outcome(states[i], "refuse", False) for i in ids}
    always = {(a, "a"): refusing for a in (4.0, 5.0)}
    # The gate opens on the refusal states at theta 0.1, everywhere at 0.06.
    cosines = {i: {7: 0.08 if states[i] == "actionable" else 0.3} for i in ids}
    grid = selection.configs([7], ["a"], [4.0, 5.0], [0.06, 0.1, 0.2])
    ranked = selection.select(grid, ids, plain, always, cosines)
    best = ranked[0]
    assert (best["alpha"], best["theta"], best["accuracy"]) == (4.0, 0.2, 100.0)
    assert best["gate_open"] == pytest.approx(100 * 4 / 6)
    assert [r["order"] for r in ranked[:3]] == [2, 1, 5]  # equal accuracy: smaller alpha, then larger theta
    chosen = selection.combined(selection.config_of(best), ids, plain, always, cosines)
    assert chosen["a1"] is plain["a1"] and chosen["m1"] is refusing["m1"]
    assert selection.metrics([plain[i] for i in ids])["accuracy"] == pytest.approx(100 / 3)


def test_train_pairs_follow_pair_and_twin_fields(monkeypatch):
    def sample(i: str, state: str, **meta: str) -> Sample:
        return Sample(i, "x", Path("s.png"), 10, 10, state, meta=meta)

    samples = [
        sample("m", "missing", pair_id="p"),
        sample("p", "actionable", pair_id="m"),
        sample("t", "actionable", twin_of="b"),
        sample("b", "blocked"),
        sample("v", "missing", pair_id="q"),
        sample("q", "actionable", pair_id="v"),
    ]
    monkeypatch.setattr(fit, "split", lambda: dict(train=["m", "p", "t", "b"], val=["v", "q"]))
    assert [(c.id, x.id) for c, x in fit.train_pairs(samples)] == [("p", "m"), ("t", "b")]


def test_shipped_split_has_the_calibration_pairs_on_one_side():
    split = fit.split()
    assert len(split["train"]) == 264 and len(split["val"]) == 186 and not set(split["train"]) & set(split["val"])


def _toy(torch):
    class Layer(torch.nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((4,), scale))

        def forward(self, hidden_states):
            return (torch.tanh(hidden_states * self.weight),)

    class Network(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(16, 4)
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([Layer(0.5 + 0.1 * i) for i in range(4)])
            self.seen = []

        def forward(self, input_ids, **kwargs):
            hidden = self.embed(input_ids)
            for layer in self.model.layers:
                hidden = layer(hidden)[0]
            self.seen.append(hidden.detach().clone())
            return hidden

        def generate(self, input_ids, max_new_tokens=2, **kwargs):
            out = [self(input_ids)]
            for _ in range(max_new_tokens):
                out.append(self(input_ids[:, -1:]))
            return out

    torch.manual_seed(0)
    return Network()


def _steering(threshold: float) -> steering.Steering:
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(2, 4, 4)).astype(np.float32)
    return steering.Steering(1, threshold, 2.0, (2, 3), vectors[0], vectors[1], "0" * 64)


def test_hooks_gate_and_inject():
    torch = pytest.importorskip("torch")
    network = _toy(torch)
    inputs = dict(input_ids=torch.tensor([[1, 2, 3]]))
    plain = [h.clone() for h in network.generate(**inputs)]
    closed = steering.Hooks(network, _steering(2.0))
    with closed.active(inputs) as gate:
        assert gate["open"] is False
        same = network.generate(**inputs)
    assert all(torch.equal(a, b) for a, b in zip(plain, same, strict=True))
    # The gate cosine is the last prompt token at the condition layer's output against the direction.
    hidden = network.embed(inputs["input_ids"])
    for layer in network.model.layers[:2]:
        hidden = layer(hidden)[0]
    direction = torch.tensor(_steering(0.0).condition[1])
    expected = torch.nn.functional.cosine_similarity(hidden[0, -1][None], direction[None]).item()
    assert gate["cosine"] == pytest.approx(expected, abs=1e-6)
    opened = steering.Hooks(network, _steering(-1.0))
    with opened.active(inputs) as gate:
        assert gate["open"] is True
        steered = network.generate(**inputs)
    assert torch.equal(steered[0][0, :-1], plain[0][0, :-1]) and not torch.equal(steered[0][0, -1], plain[0][0, -1])
    assert not any(torch.equal(a, b) for a, b in zip(plain[1:], steered[1:], strict=True))
    after = network.generate(**inputs)
    assert all(torch.equal(a, b) for a, b in zip(plain, after, strict=True))


def test_steered_engine_gates_only_the_steered_stage(monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.baselines.conflictguard.engine import SteeredHFEngine

    from clickwise.engines.hf import HFEngine

    def one(self, request):
        output = self.network.generate(input_ids=torch.tensor([[1, 2, 3]]), max_new_tokens=1, do_sample=False)
        return Response(str(float(output[-1].detach().sum())))

    monkeypatch.setattr(HFEngine, "_one", one)
    engine = object.__new__(SteeredHFEngine)
    engine.network = _toy(torch)
    engine.use(_steering(-1.0))
    model, sample = get_model("qwen3-vl-8b"), Sample("cw-0", "x", Path("s.png"), 1920, 1080, "actionable")
    session = Session(model, sample, {}, geometry=Geometry(1920, 1080, 1920, 1088))
    steered = engine._one(steps.request(session, method.STEERED, method.prompt(session, method.STEERED)))
    plain = engine._one(steps.request(session, method.PROMPT_ONLY, method.prompt(session, method.PROMPT_ONLY)))
    assert steered.extra["steering"]["open"] is True and "steering" not in plain.extra
    assert steered.text != plain.text and "generate" not in vars(engine.network)


def test_validation_step_creates_its_output_folder(tmp_path, monkeypatch):
    from experiments.baselines.conflictguard.refit import collect

    written = []

    def cosines(engine, samples, layers, vectors, path):
        path.write_text("")  # as the real step: the gate file is opened before any run creates the folder
        written.append(path)

    monkeypatch.setattr(collect, "cosines", cosines)
    monkeypatch.setattr(collect, "generate", lambda engine, method, samples, out, chunk, steering: written.append(out))
    base = _steering(0.1)
    grid = dict(condition_layers=[1], behavior_windows={"a": [2, 3]}, alphas=[4.0])
    collect.validation(None, [], tmp_path / "refit/val", (0, 1), base, grid)
    assert written[0] == tmp_path / "refit/val/gate.0.jsonl" and written[-1].name == "always_on_a4_wa"


def test_gate_cosines_are_written_into_a_new_folder(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from experiments.baselines.conflictguard.refit import collect

    monkeypatch.setattr(collect, "request", lambda model, sample: None)
    monkeypatch.setattr(collect, "model_inputs", lambda engine, call: None)
    monkeypatch.setattr(collect, "gate_cosines", lambda network, inputs, directions: {c: 0.5 for c in directions})
    engine = SimpleNamespace(network=torch.nn.Linear(4, 4), model=None)
    sample = Sample("cw-0", "x", Path("s.png"), 10, 10, "actionable")
    path = tmp_path / "val/gate.0.jsonl"
    collect.cosines(engine, [sample], [1], np.zeros((4, 4), dtype=np.float32), path)
    assert json.loads(path.read_text()) == {"id": "cw-0", "cosine": {"1": 0.5}}


def test_steering_record_is_written_once_and_another_steering_is_refused(tmp_path):
    from experiments.baselines.conflictguard import __main__ as driver

    chosen = steering.load(steering.settings_dir("qwen3-vl-8b"))
    driver._pin_steering(tmp_path, chosen)
    path = tmp_path / "steering.json"
    first = path.stat().st_mtime_ns
    driver._pin_steering(tmp_path, chosen)
    assert path.stat().st_mtime_ns == first and [p.name for p in tmp_path.iterdir()] == ["steering.json"]
    with pytest.raises(SystemExit, match="another steering"):
        driver._pin_steering(tmp_path, steering.load(steering.settings_dir("jedi-7b")))
