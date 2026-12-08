"""vLLM engine (Supp. C): offline batched greedy decoding with the model's own chat template."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..models.base import Model
from .base import Request, Response
from .chat import ChatRenderer, chat_messages
from .labels import decide_label, margin, side_logprobs

TOP_LOGPROBS = 200  # first judgment pass; a variant outside the top tokens triggers a full-vocabulary pass


def sampling(request: Request, stop_token_ids: list[int], *, logprobs: int | None = None) -> dict[str, Any]:
    """Sampling parameters of a request: greedy, seed 0, no penalties; a judgment reads one token."""
    if request.labels:
        return dict(
            n=1,
            temperature=0.0,
            max_tokens=1,
            seed=0,
            repetition_penalty=1.0,
            skip_special_tokens=True,
            logprobs=logprobs or TOP_LOGPROBS,
        )
    return dict(
        n=1,
        temperature=0.0,
        top_p=1.0,
        min_p=0.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        repetition_penalty=1.0,
        max_tokens=int(request.max_new_tokens),
        stop_token_ids=list(stop_token_ids),
        stop=list(request.stop) or None,
        include_stop_str_in_output=True,
        seed=0,
        skip_special_tokens=True,
    )


def engine_options(model: Model) -> dict[str, Any]:
    """Arguments of vllm.LLM that do not depend on the checkpoint location."""
    spec, options = model.spec, model.spec.vllm
    width, height = options["profile_image"]
    kwargs: dict[str, Any] = dict(
        dtype=options["dtype"],
        trust_remote_code=bool(options.get("weights_trust_remote_code", options.get("trust_remote_code", False))),
        tokenizer_mode="auto" if options.get("use_fast_processor", True) else "slow",
        seed=0,
        generation_config="vllm",
        max_model_len=int(options["max_model_len"]),
        max_num_seqs=int(options["max_num_seqs"]),
        gpu_memory_utilization=float(options["gpu_memory_utilization"]),
        tensor_parallel_size=int(options.get("tensor_parallel_size", 1)),
        limit_mm_per_prompt={"image": {"count": 1, "width": int(width), "height": int(height)}},
        enable_prefix_caching=True,
        max_logprobs=-1,
        logprobs_mode="raw_logprobs",
    )
    processor_kwargs = dict(spec.image.get("processor_kwargs", {}))
    if not options.get("use_fast_processor", True):
        processor_kwargs["use_fast"] = False
    if processor_kwargs:
        kwargs["mm_processor_kwargs"] = processor_kwargs
    return kwargs


class VLLMEngine:
    """Runs requests of one local model through vLLM."""

    name = "vllm"

    def __init__(self, model: Model, model_path: str | Path | None = None, **overrides: Any) -> None:
        import vllm

        self.model = model
        self.chat = ChatRenderer(model, model_path)
        self.stop_token_ids = list(model.spec.generation["stop_token_ids"])
        if self.chat.tokenizer.eos_token_id not in self.stop_token_ids:
            raise RuntimeError("the tokenizer's end-of-sequence token is not among the configured stop tokens")
        self.options = {**engine_options(model), **overrides}
        self.placeholder = model.spec.vllm.get("image_placeholder")
        self.llm = vllm.LLM(model=self.chat.weights_path, tokenizer=self.chat.weights_path, **self.options)

    def close(self) -> None:
        del self.llm

    def generate(self, requests: Sequence[Request]) -> list[Response]:
        prepared = [self._prepare(r) for r in requests]
        outputs = self._run(prepared, [sampling(r, self.stop_token_ids) for r in requests])
        responses: list[Response | None] = [None] * len(requests)
        retry = []
        for i, (request, item, output) in enumerate(zip(requests, prepared, outputs, strict=True)):
            if request.labels:
                responses[i] = self._judgment(request, item, output, top=TOP_LOGPROBS)
                if responses[i] is None:
                    retry.append(i)
            else:
                responses[i] = self._completion(request, item, output)
        if retry:
            params = [sampling(requests[i], self.stop_token_ids, logprobs=-1) for i in retry]
            for i, output in zip(retry, self._run([prepared[i] for i in retry], params), strict=True):
                responses[i] = self._judgment(requests[i], prepared[i], output, top=None)
        return [r for r in responses if r is not None]

    def _prepare(self, request: Request) -> dict[str, Any]:
        image = self.chat.load_image(request)
        messages = chat_messages(request, image, self.chat.image_kwargs)
        inputs = self.chat.inputs(messages, request.prefill)
        self.chat.check_geometry(inputs, request.geometry)
        text = self.chat.text(messages, request.prefill)
        expected = inputs["input_ids"][0].tolist()
        if len(expected) + request.max_new_tokens > self.options["max_model_len"]:
            raise RuntimeError(f"prompt ({len(expected)} tokens) plus the output limit exceeds max_model_len")
        item: dict[str, Any] = dict(text=text, image=image, expected=expected)
        if request.labels:
            item["paths"], item["variants"] = self.chat.label_variants(text, request.labels)
        return item

    def _run(self, prepared: list[dict[str, Any]], params: list[dict[str, Any]]) -> list[Any]:
        from vllm import SamplingParams
        from vllm.inputs import TextPrompt

        prompts: list[TextPrompt] = []
        for item in prepared:
            text = item["text"]
            if self.placeholder:
                source, target = self.placeholder
                text = text.replace(source, target)
            prompts.append(TextPrompt(prompt=text, multi_modal_data={"image": item["image"]}))
        outputs = self.llm.generate(prompts, [SamplingParams(**p) for p in params], use_tqdm=False)
        for item, output in zip(prepared, outputs, strict=True):
            if list(output.prompt_token_ids or []) != item["expected"]:
                raise RuntimeError("vLLM tokenized the prompt differently from the model's processor")
        return list(outputs)

    def _completion(self, request: Request, item: dict[str, Any], output: Any) -> Response:
        completion = output.outputs[0]
        ids = list(completion.token_ids)
        text = self.chat.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return Response(
            text,
            input_tokens=len(item["expected"]),
            output_tokens=len(ids),
            cap=len(ids) >= request.max_new_tokens,
            extra=dict(finish_reason=completion.finish_reason),
        )

    def _judgment(self, request: Request, item: dict[str, Any], output: Any, top: int | None) -> Response | None:
        """Read the label from the first-token distribution; None if the top tokens do not settle it exactly."""
        returned = output.outputs[0].logprobs[0]
        logprobs = {int(token): float(value.logprob) for token, value in returned.items()}
        ranked = [
            float(v.logprob)
            for v in returned.values()
            if top is None or getattr(v, "rank", None) is None or v.rank <= top
        ]
        lower, _, exact = side_logprobs(logprobs, item["variants"], floor=min(ranked))
        if not exact:
            if top is None:
                raise RuntimeError("a label token is missing from the full-vocabulary distribution")
            return None
        first = {label: path[0] for label, path in item["paths"].items()}
        label = decide_label(lower, first)
        ids = [*item["paths"][label], self.chat.tokenizer.eos_token_id]
        text = self.chat.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return Response(
            text,
            input_tokens=len(item["expected"]),
            output_tokens=len(ids),
            cap=len(ids) >= request.max_new_tokens,
            label=label,
            margin=margin(lower) if set(lower) == {"Yes", "No"} else None,
            extra=dict(side_logprobs=lower),
        )
