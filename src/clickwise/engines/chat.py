"""Chat rendering shared by the local engines: messages, the model's chat template, token-level checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..geometry import Geometry
from ..models.base import Model
from .base import USER, Request


def chat_messages(request: Request, image: Any, image_kwargs: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Chat messages of a request. The screenshot is the first content block of the first user turn."""
    messages: list[dict[str, Any]] = []
    if request.system:
        messages.append({"role": "system", "content": [{"type": "text", "text": request.system}]})
    pending_image = True
    for turn in request.turns:
        content: list[dict[str, Any]] = [{"type": "text", "text": turn.text}]
        if turn.role == USER and pending_image:
            content.insert(0, {"type": "image", "image": image, **(image_kwargs or {})})
            pending_image = False
        messages.append({"role": turn.role, "content": content})
        if turn.role != USER:
            # An earlier answer is plain text, never hidden reasoning.
            messages[-1]["reasoning_content"] = ""
    return messages


def resolve_checkpoint(checkpoint: str, revision: str | None, path: str | Path | None = None) -> str:
    """Local folder of a checkpoint: the given path, or the Hugging Face snapshot of checkpoint@revision."""
    if path:
        return str(path)
    from huggingface_hub import snapshot_download

    return snapshot_download(checkpoint, revision=revision)


class ChatRenderer:
    """The model's processor: renders requests exactly as the model was trained to read them."""

    def __init__(
        self,
        model: Model,
        model_path: str | Path | None = None,
        checkpoint: tuple[str, str | None] | None = None,
    ) -> None:
        """Load the processor of the model.

        Args:
            model: the model to render for.
            model_path: local folder of the weights; replaces the checkpoint download.
            checkpoint: (checkpoint, revision) of the weights when they differ from the model's own; such a
                transformers-format checkpoint carries its own processor.
        """
        import transformers

        spec, options = model.spec, model.spec.vllm
        processor = None
        if checkpoint is None:
            if spec.checkpoint is None:
                raise ValueError(f"{spec.name} has no local checkpoint")
            checkpoint = (spec.checkpoint, spec.revision)
            if options.get("processor_checkpoint"):
                processor = (options["processor_checkpoint"], options.get("processor_revision"))
        self.model = model
        self.weights_path = resolve_checkpoint(*checkpoint, model_path)
        self.processor_path = resolve_checkpoint(*processor) if processor else self.weights_path
        self.image_kwargs = dict(spec.image.get("processor_kwargs", {}))
        self.processor = transformers.AutoProcessor.from_pretrained(
            self.processor_path,
            trust_remote_code=bool(options.get("trust_remote_code", False)),
            use_fast=bool(options.get("use_fast_processor", True)),
            **self.image_kwargs,
        )
        self.tokenizer = self.processor.tokenizer
        self.template_kwargs = dict(spec.chat_template_kwargs)

    def load_image(self, request: Request) -> Any:
        """The screenshot of a request as an RGB image."""
        from PIL import Image

        with Image.open(request.image) as source:
            return source.convert("RGB")

    def text(self, messages: list[dict[str, Any]], prefill: str | None) -> str:
        """Prompt text: the chat template with the generation prompt, then the assistant prefill."""
        rendered = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self.template_kwargs
        )
        return rendered + (prefill or "")

    def inputs(self, messages: list[dict[str, Any]], prefill: str | None) -> Any:
        """Model inputs of the same prompt (tokens and image tensors)."""
        import torch

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            **self.template_kwargs,
        )
        if prefill:
            extra = self.tokenizer.encode(prefill, add_special_tokens=False)
            length = inputs["input_ids"].shape[-1]
            for key in list(inputs.keys()):
                value = inputs[key]
                if key != "pixel_values" and hasattr(value, "dim") and value.dim() == 2 and value.shape[-1] == length:
                    fill = (
                        torch.tensor([extra])
                        if key == "input_ids"
                        else torch.full((1, len(extra)), int(key == "attention_mask"))
                    )
                    inputs[key] = torch.cat([value, fill.to(value.dtype)], dim=-1)
        return inputs

    def check_geometry(self, inputs: Any, geometry: Geometry) -> None:
        """Fail if the processor resized the image to another size than the prompt states."""
        grid = inputs.get("image_grid_thw")
        if grid is None:
            return
        patch = int(self.processor.image_processor.patch_size)
        _, rows, columns = (int(v) for v in grid[0].tolist())
        if (columns * patch, rows * patch) != (geometry.model_width, geometry.model_height):
            raise RuntimeError(
                f"processor resized the image to {columns * patch}x{rows * patch}, "
                f"the model config gives {geometry.model_width}x{geometry.model_height}"
            )

    def label_variants(self, text: str, labels: tuple[str, ...]) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
        """Token paths of each label after the prefill, and the first tokens of its capitalization variants.

        Returns:
            (paths, variants): label -> tokens of `label"}`; label -> first token ids of the label and its
            lowercase form. The lowercase form counts only if it is one token for every label.
        """
        encode = lambda value: self.tokenizer.encode(value, add_special_tokens=False)  # noqa: E731
        base = encode(text)
        paths, variants = {}, {}
        for label in labels:
            full = encode(text + label + '"}')
            if full[: len(base)] != base or len(encode(label)) != 1 or full[len(base)] != encode(label)[0]:
                raise RuntimeError(f"label {label!r} is not a single token after the prefill")
            paths[label] = full[len(base) :]
            variants[label] = [paths[label][0]]
            lower, lowered = encode(label.lower()), encode(text + label.lower() + '"}')
            if (
                label.lower() != label
                and lowered[: len(base)] == base
                and len(lower) == 1
                and lowered[len(base)] == lower[0]
            ):
                variants[label].append(lower[0])
        if any(len(ids) == 1 for ids in variants.values()):
            if tuple(labels) == ("Yes", "No"):
                raise RuntimeError("the lowercase Yes/No forms are not single tokens for this tokenizer")
            variants = {label: ids[:1] for label, ids in variants.items()}
        tokens = [t for ids in variants.values() for t in ids]
        if len(tokens) != len(set(tokens)):
            raise RuntimeError("label variants share a token")
        return paths, variants
