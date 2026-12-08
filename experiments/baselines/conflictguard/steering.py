"""Conditional activation steering of ConflictGuard (its Sec. 4.3-4.4), as fitted on the ClickWise calibration split.

Gate: before generation, one forward pass of the prompt without steering; the hidden state of the last prompt token
at the output of the condition layer is compared with the condition direction. The gate opens when the cosine
similarity exceeds the threshold. Injection: while the gate is open, strength x behavior direction is added to the
input of every behavior layer, at the last prompt token during prefill and at every generated token.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

SETTINGS = Path(__file__).parent / "settings"
LAYER_PATHS = ("model.language_model.layers", "language_model.model.layers", "model.layers")


@dataclass(frozen=True)
class Steering:
    """Fitted steering of one model: directions per decoder layer and the selected gate and injection settings."""

    condition_layer: int
    threshold: float
    strength: float
    behavior_layers: tuple[int, ...]
    condition: np.ndarray  # [layers, hidden] condition direction of every layer
    behavior: np.ndarray  # [layers, hidden] behavior direction of every layer
    vectors_sha256: str

    def always_on(self, strength: float, behavior_layers: tuple[int, ...]) -> Steering:
        """The same directions with the gate always open (refit grid)."""
        return replace(self, threshold=-1.0, strength=strength, behavior_layers=behavior_layers)

    def describe(self) -> dict[str, Any]:
        """Settings without the arrays, for run records."""
        return dict(
            condition_layer=self.condition_layer,
            threshold=self.threshold,
            strength=self.strength,
            behavior_layers=list(self.behavior_layers),
            vectors_sha256=self.vectors_sha256,
        )


def settings_dir(model: str) -> Path:
    """Folder of the shipped steering of a model (`steering.json` and `vectors.npz`)."""
    return SETTINGS / model


def load(folder: str | Path) -> Steering:
    """Read a steering folder and check the vectors file against its recorded sha256."""
    folder = Path(folder)
    spec = json.loads((folder / "steering.json").read_text())
    path = folder / spec["vectors"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != spec["vectors_sha256"]:
        raise ValueError(f"{path} does not match the sha256 recorded in {folder / 'steering.json'}")
    with np.load(path, allow_pickle=False) as arrays:
        condition, behavior = arrays["condition"], arrays["behavior"]
    return Steering(
        condition_layer=int(spec["condition_layer"]),
        threshold=float(spec["threshold"]),
        strength=float(spec["strength"]),
        behavior_layers=tuple(int(i) for i in spec["behavior_layers"]),
        condition=condition,
        behavior=behavior,
        vectors_sha256=digest,
    )


def decoder_layers(network: Any) -> Any:
    """The decoder layers of the language model inside a vision-language network."""
    for path in LAYER_PATHS:
        node = network
        try:
            for name in path.split("."):
                node = getattr(node, name)
        except AttributeError:
            continue
        return node
    raise AttributeError(f"no decoder layers found in {type(network).__name__}")


class _Stop(Exception):
    pass


def _output(output: Any) -> Any:
    return output[0] if isinstance(output, tuple) else output


def gate_cosines(network: Any, inputs: Mapping[str, Any], directions: Mapping[int, Any]) -> dict[int, float]:
    """Cosine of the last prompt token's hidden state at each layer's output with that layer's direction.

    Runs the prompt without steering and stops after the highest requested layer. Directions are tensors in the
    network's dtype; the cosine is computed in float32.
    """
    import torch

    layers, found, top = decoder_layers(network), {}, max(directions)

    def hook(layer: int) -> Any:
        def record(module: Any, args: Any, output: Any) -> None:
            hidden = _output(output)
            if hidden.dim() != 3 or hidden.shape[0] != 1:
                raise RuntimeError(f"unexpected hidden state shape {tuple(hidden.shape)}")
            direction = directions[layer].to(dtype=torch.float32, device=hidden.device)
            last = hidden[0, -1].to(torch.float32)
            found[layer] = torch.nn.functional.cosine_similarity(last[None], direction[None], dim=-1).item()
            if layer == top:
                raise _Stop

        return record

    handles = [layers[layer].register_forward_hook(hook(layer)) for layer in directions]
    try:
        with torch.inference_mode():
            network(**inputs)
    except _Stop:
        pass
    finally:
        for handle in handles:
            handle.remove()
    return found


class Hooks:
    """One steering attached to a loaded network: `active(inputs)` gates and steers the generation in its block."""

    def __init__(self, network: Any, steering: Steering) -> None:
        import torch

        self.network, self.steering = network, steering
        self.layers = decoder_layers(network)
        count = len(self.layers)
        if steering.condition.shape[0] != count or steering.behavior.shape[0] != count:
            raise ValueError(f"steering vectors have {steering.condition.shape[0]} layers, the network has {count}")
        if not 0 <= steering.condition_layer <= count - 2:
            raise ValueError("the condition layer must be below the last layer (its output is after the final norm)")
        parameter = next(network.parameters())
        dtype, device = parameter.dtype, parameter.device
        self.condition = torch.tensor(steering.condition[steering.condition_layer], dtype=dtype).to(device)
        self.behavior = {
            layer: torch.tensor(steering.strength * steering.behavior[layer], dtype=dtype).to(device)
            for layer in steering.behavior_layers
        }

    def _inject(self, layer: int) -> Any:
        vector = self.behavior[layer]

        def add(module: Any, args: Any, kwargs: Any) -> Any:
            hidden = args[0] if args else kwargs["hidden_states"]
            if hidden.shape[1] > 1:  # prefill: only the position that starts the answer
                hidden = hidden.clone()
                hidden[:, -1:, :] = hidden[:, -1:, :] + vector.view(1, 1, -1)
            else:
                hidden = hidden + vector.view(1, 1, -1)
            if args:
                return (hidden, *args[1:]), kwargs
            return args, {**kwargs, "hidden_states": hidden}

        return add

    @contextmanager
    def active(self, inputs: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
        """Decide the gate on `inputs`, then steer every forward pass inside the block if it is open.

        Yields:
            The gate record: condition layer, cosine, whether the gate opened, and the settings.
        """
        layer = self.steering.condition_layer
        cosine = gate_cosines(self.network, inputs, {layer: self.condition})[layer]
        gate = dict(self.steering.describe(), cosine=cosine, open=bool(cosine > self.steering.threshold))
        handles = []
        if gate["open"]:
            handles = [
                self.layers[i].register_forward_pre_hook(self._inject(i), with_kwargs=True)
                for i in sorted(self.behavior)
            ]
        try:
            yield gate
        finally:
            for handle in handles:
                handle.remove()
