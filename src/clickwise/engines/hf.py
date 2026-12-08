"""Transformers engine: the same prompts and reading rules as the vLLM engine, one request at a time.

Used where hidden states must be reachable (activation-steering baselines).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..models.base import Model, ModelSpec
from .base import Request, Response
from .chat import ChatRenderer, chat_messages
from .labels import decide_label, margin, side_logprobs


def weights_checkpoint(spec: ModelSpec) -> tuple[str, str | None]:
    """Checkpoint and revision this engine loads: `hf.checkpoint` when the config names one, else the model's own."""
    if spec.hf.get("checkpoint"):
        return spec.hf["checkpoint"], spec.hf.get("revision")
    if spec.checkpoint is None:
        raise ValueError(f"{spec.name} has no local checkpoint")
    return spec.checkpoint, spec.revision


class HFEngine:
    """Runs requests of one local model with transformers, greedy decoding."""

    name = "hf"

    def __init__(self, model: Model, model_path: str | Path | None = None, device: str = "cuda:0") -> None:
        import torch
        import transformers

        self.torch = torch
        self.model = model
        self.chat = ChatRenderer(model, model_path, checkpoint=weights_checkpoint(model.spec))
        self.device = device
        self.stop_token_ids = list(model.spec.generation["stop_token_ids"])
        loader = getattr(transformers, model.spec.hf.get("loader", "AutoModelForImageTextToText"))
        self.network = loader.from_pretrained(
            self.chat.weights_path,
            dtype=getattr(torch, model.spec.vllm.get("dtype", "bfloat16")),
            trust_remote_code=bool(model.spec.vllm.get("trust_remote_code", False)),
            attn_implementation=model.spec.hf.get("attention", "sdpa"),
            low_cpu_mem_usage=True,
            device_map={"": device},
        ).eval()

    def close(self) -> None:
        del self.network

    def generate(self, requests: Sequence[Request]) -> list[Response]:
        return [self._one(request) for request in requests]

    def _one(self, request: Request) -> Response:
        messages = chat_messages(request, self.chat.load_image(request), self.chat.image_kwargs)
        inputs = self.chat.inputs(messages, request.prefill)
        self.chat.check_geometry(inputs, request.geometry)
        inputs = inputs.to(self.device)
        length = int(inputs["input_ids"].shape[-1])
        if request.labels:
            return self._judgment(request, messages, inputs, length)
        kwargs: dict[str, Any] = dict(
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            max_new_tokens=request.max_new_tokens,
            eos_token_id=self.stop_token_ids,
        )
        if request.stop:
            kwargs.update(stop_strings=list(request.stop), tokenizer=self.chat.tokenizer)
        with self.torch.inference_mode():
            generated = self.network.generate(**inputs, **kwargs)
        ids = generated[0, length:].tolist()
        text = self.chat.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return Response(text, input_tokens=length, output_tokens=len(ids), cap=len(ids) >= request.max_new_tokens)

    def _judgment(self, request: Request, messages: list[dict[str, Any]], inputs: Any, length: int) -> Response:
        assert request.labels is not None
        paths, variants = self.chat.label_variants(self.chat.text(messages, request.prefill), request.labels)
        with self.torch.inference_mode():
            logits = self.network(**inputs).logits[0, -1].float()
        values = self.torch.log_softmax(logits, dim=-1)
        logprobs = {token: float(values[token]) for ids in variants.values() for token in ids}
        lower, _, _ = side_logprobs(logprobs, variants)
        label = decide_label(lower, {name: path[0] for name, path in paths.items()})
        ids = [*paths[label], self.chat.tokenizer.eos_token_id]
        text = self.chat.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return Response(
            text,
            input_tokens=length,
            output_tokens=len(ids),
            label=label,
            margin=margin(lower) if set(lower) == {"Yes", "No"} else None,
            extra=dict(side_logprobs=lower),
        )
