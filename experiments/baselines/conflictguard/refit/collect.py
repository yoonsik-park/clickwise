"""GPU steps of the refit: hidden states of the train pairs, validation generations, and the real-gate check."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from clickwise import runner
from clickwise.data import Sample
from clickwise.engines.base import Request
from clickwise.engines.chat import chat_messages
from clickwise.engines.hf import HFEngine
from clickwise.methods import Session, steps
from clickwise.models.base import Model

from ..engine import SteeredHFEngine
from ..method import PROMPT_ONLY, prompt
from ..steering import Steering, decoder_layers, gate_cosines
from .directions import behavior_suffixes

Chunk = tuple[int, int]


def request(model: Model, sample: Sample) -> Request:
    """The ConflictGuard prompt of a sample (the call whose hidden states define the gate)."""
    session = Session(model, sample, {})
    return steps.request(session, PROMPT_ONLY, prompt(session, PROMPT_ONLY))


def model_inputs(engine: HFEngine, call: Request, prefill: str | None = None) -> Any:
    """Model inputs of a call as the engine builds them, optionally continued by an assistant prefill."""
    messages = chat_messages(call, engine.chat.load_image(call), engine.chat.image_kwargs)
    inputs = engine.chat.inputs(messages, prefill)
    engine.chat.check_geometry(inputs, call.geometry)
    return inputs.to(engine.device)


def hidden_states(engine: HFEngine, call: Request, suffix: str | None = None) -> np.ndarray:
    """[layers, hidden] outputs of every decoder layer: at the last prompt token, or averaged over a suffix."""
    import torch

    inputs = model_inputs(engine, call, suffix)
    with torch.inference_mode():
        states = engine.network(**inputs, output_hidden_states=True).hidden_states
    if len(states) != len(decoder_layers(engine.network)) + 1:
        raise RuntimeError(f"expected one hidden state per layer plus the embeddings, got {len(states)}")
    if suffix is None:
        return torch.stack([h[0, -1] for h in states[1:]]).float().cpu().numpy()
    tokenizer = engine.chat.tokenizer
    count = len(tokenizer.encode(suffix, add_special_tokens=False))
    if tokenizer.decode(inputs["input_ids"][0, -count:]) != suffix:
        raise RuntimeError(f"the suffix {suffix!r} is not the last tokens of the rendered input")
    return torch.stack([h[0, -count:].mean(0) for h in states[1:]]).float().cpu().numpy()


def extract(engine: HFEngine, pairs: Sequence[tuple[Sample, Sample]], path: Path) -> None:
    """Hidden states of (clean, conflict) pairs: the condition rows and the behavior rows, positive first."""
    model, condition, behavior, examples = engine.model, [], [], ("", "")
    for clean, conflict in pairs:
        clean_call = request(model, clean)
        condition += [hidden_states(engine, request(model, conflict)), hidden_states(engine, clean_call)]
        examples = behavior_suffixes(model, clean_call.geometry)
        behavior += [hidden_states(engine, clean_call, suffix) for suffix in examples]
    np.savez(path.with_suffix(".npz"), condition=np.stack(condition), behavior=np.stack(behavior))
    path.with_suffix(".json").write_text(json.dumps(dict(pairs=len(pairs), refusal=examples[0], click=examples[1])))


def cosines(
    engine: HFEngine, samples: Sequence[Sample], layers: Sequence[int], vectors: np.ndarray, path: Path
) -> None:
    """Gate cosine of each sample at each candidate condition layer (one prompt forward pass per sample)."""
    import torch

    parameter = next(engine.network.parameters())
    directions = {c: torch.tensor(vectors[c], dtype=parameter.dtype).to(parameter.device) for c in layers}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for sample in samples:
            found = gate_cosines(engine.network, model_inputs(engine, request(engine.model, sample)), directions)
            handle.write(json.dumps(dict(id=sample.id, cosine={str(c): v for c, v in found.items()})) + "\n")


def generate(
    engine: SteeredHFEngine, method: str, samples: Sequence[Sample], out: Path, chunk: Chunk, steering: Steering
) -> None:
    """Run one method on the validation samples (this chunk of them) under a steering."""
    engine.use(steering)
    runner.run(engine.model.name, [method], samples, out, engine=engine, shard=chunk, batch_size=8)


def validation(
    engine: SteeredHFEngine, samples: Sequence[Sample], out: Path, chunk: Chunk, base: Steering, grid: dict[str, Any]
) -> None:
    """Prompt-only, vanilla grounding and always-on outputs of every (alpha, window), plus gate cosines."""
    out.mkdir(parents=True, exist_ok=True)
    mine = [s for i, s in enumerate(sorted(samples, key=lambda s: s.id)) if i % chunk[1] == chunk[0]]
    cosines(engine, mine, grid["condition_layers"], base.condition, out / f"gate.{chunk[0]}.jsonl")
    generate(engine, "conflictguard-prompt-only", samples, out / "prompt_only", chunk, base)
    generate(engine, "vanilla-grounding", samples, out / "grounding", chunk, base)
    for window, layers in grid["behavior_windows"].items():
        for alpha in grid["alphas"]:
            always = base.always_on(alpha, tuple(layers))
            generate(engine, "conflictguard", samples, out / f"always_on_a{alpha:g}_w{window}", chunk, always)
