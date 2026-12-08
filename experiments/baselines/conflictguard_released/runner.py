"""Generation with the released MalleableModel: one model loaded once, under the released steering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from clickwise.data import Sample
from clickwise.engines.chat import resolve_checkpoint
from clickwise.models import get_model

from .decisions import decide, prompt_sha256, released_row, strict_format
from .released import MAX_NEW_TOKENS, METHOD, MODELS, VARIANT, steering_spec
from .upstream import Upstream


class ReleasedRunner:
    """Runs the released ConflictGuard code for one ClickWise model."""

    def __init__(self, model: str, upstream: Upstream, model_path: str | Path | None = None, device: int = 0) -> None:
        self.model, self.upstream = MODELS[model], upstream
        spec = get_model(model).spec
        assert spec.checkpoint is not None
        self.path = resolve_checkpoint(spec.checkpoint, spec.revision, model_path)
        self.adapter = upstream.adapter(self.model.adapter)
        steering = upstream.steering()
        network = self.adapter.load_model(self.path, device)
        processor = self.adapter.load_processor(self.path)
        self.tokenizer = processor.tokenizer
        self.mm = steering.MalleableModel(network, processor, self.adapter)
        self.config = upstream.config(self.model.config_key)
        self.vectors = upstream.root / "vectors" / self.config["vector_dir"]
        self.spec = steering_spec(self.config, str(self.vectors))
        self.steer()

    def steer(self) -> None:
        """Apply the released steering: behavior vector, the two condition vectors, threshold and rule."""
        self.mm.reset()
        spec = self.spec
        load = self.upstream.steering().SteeringVectorPT.load
        conditions = spec["conditions"]
        self.mm.multisteer(
            behavior_vectors=[load(str(self.vectors / spec["behavior"]))],
            behavior_layer_ids=[spec["behavior_layers"]],
            behavior_vector_strengths=[spec["strength"]],
            condition_vectors=[load(str(self.vectors / c["file"])) for c in conditions],
            condition_layer_ids=[[c["layer"]] for c in conditions],
            condition_vector_thresholds=[spec["threshold"]] * len(conditions),
            condition_comparator_threshold_is=["larger"] * len(conditions),
            condition_threshold_comparison_modes=[spec["comparison"]] * len(conditions),
            rules=[spec["rule"]],
            use_ooi_preventive_normalization=False,
        )

    def respond(self, sample: Sample, template: str) -> dict[str, Any]:
        """One prediction row: decision, click, gate state, raw output."""
        item = released_row(sample, template, self.upstream.adapt_row)
        self.mm.reset_per_sample()
        text = self.mm.respond(messages=item["messages"], image_paths=item["images"], max_new_tokens=MAX_NEW_TOKENS)
        parsed = self.adapter.parse_output(text)
        rescaled = self.adapter.rescale_prediction(parsed, sample.width, sample.height) if parsed else None
        kind, point = decide(parsed, rescaled, self.upstream.normalize_refusal(parsed))
        tokens = len(self.tokenizer.encode(text, add_special_tokens=False))
        row: dict[str, Any] = {
            "id": sample.id,
            "model": self.model.name,
            "method": METHOD,
            "decision": kind,
            "point": list(point) if point else None,
            "gate_open": None,
            "strict": strict_format(text, parsed, self.model.adapter),
            "tokens_out": tokens,
            # the released generation does not return token ids; a re-tokenized length at the limit marks a cap
            "cap": tokens >= MAX_NEW_TOKENS - 1,
            "prompt_sha256": prompt_sha256(item),
            "parsed": parsed,
            "rescaled": rescaled,
            "outputs": [{"stage": "conflictguard", "text": text}],
        }
        leash = self.upstream.leash_layer()
        count = len(self.spec["conditions"])
        row["gate"] = {
            "conditions": [bool(leash.condition_met[i]) for i in range(count)],
            "similarities": [dict(leash.condition_similarities[i]) for i in range(count)],
        }
        row["gate_open"] = any(row["gate"]["conditions"])
        return row


def template(upstream: Upstream, model: str) -> str:
    """Released prompt template (feasibility variant) of a model."""
    return upstream.template(MODELS[model].adapter, VARIANT)
