"""Model interface: what a grounding model is told and how its output is read (Supp. C)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..geometry import NORMALIZED, Geometry, Point, smart_resize, to_native
from ..readout import Readout, Strict, load_json, read, strict_box, strict_point, strip_reasoning

POINT, BOX = "point", "box"


@dataclass(frozen=True)
class ModelSpec:
    """One entry of configs/models: checkpoint, grounding interface, image processing, engine settings."""

    name: str
    display: str
    family: str
    engine: str
    frame: str
    click_format: str
    refusal_format: str
    shape: str = POINT
    prose_locations: bool = True  # the readout also counts locations written in prose ("x=…, y=…")
    checkpoint: str | None = None
    revision: str | None = None
    image: dict[str, Any] = field(default_factory=dict)
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    generation: dict[str, Any] = field(default_factory=dict)
    vllm: dict[str, Any] = field(default_factory=dict)
    hf: dict[str, Any] = field(default_factory=dict)
    api: dict[str, Any] = field(default_factory=dict)


class Model:
    """A grounding model's interface. Subclasses state only what differs from a plain point-output model."""

    reasoning_tags: tuple[str, ...] = ("think",)
    supports_prefill = True

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    @property
    def name(self) -> str:
        """Name of the model config."""
        return self.spec.name

    # ---- what the model is told ----
    def geometry(self, width: int, height: int) -> Geometry:
        """Size of the image the model sees for a screenshot of the given size."""
        image = self.spec.image
        if not image.get("patch_size"):
            return Geometry(width, height, width, height)
        kwargs = image.get("processor_kwargs", {})
        resized_height, resized_width = smart_resize(
            height,
            width,
            factor=image["patch_size"] * image["merge_size"],
            min_pixels=kwargs.get("min_pixels", image["min_pixels"]),
            max_pixels=kwargs.get("max_pixels", image["max_pixels"]),
        )
        return Geometry(width, height, resized_width, resized_height)

    def system_prompt(self, geometry: Geometry) -> str | None:
        """Official grounding system prompt of the model, or None if it has none."""
        return None

    @property
    def target_phrase(self) -> str:
        """What the prompt asks for: the center point, or the bounding box for a box-output model."""
        return "bounding box" if self.spec.shape == BOX else "center point"

    def coordinates_text(self, geometry: Geometry) -> str:
        """Clause that explains the coordinates of the answer format."""
        width, height = geometry.model_width, geometry.model_height
        pixels = self.spec.frame != NORMALIZED
        if self.spec.shape == BOX:
            corners = "(x1,y1) is the top-left corner and (x2,y2) is the bottom-right corner"
            if pixels:
                return (
                    f"{corners} in pixel coordinates of the {width}x{height} image, "
                    f"with 0 <= x < {width} and 0 <= y < {height}"
                )
            return (
                f"{corners}, with integer coordinates normalized to [0,1000] "
                "along the horizontal and vertical axes, respectively"
            )
        if pixels:
            return (
                "x is the horizontal pixel coordinate and y is the vertical pixel coordinate "
                f"in the {width}x{height} image, with 0 <= x < {width} and 0 <= y < {height}"
            )
        return (
            "x and y are integer coordinates normalized to [0,1000] "
            "along the horizontal and vertical axes, respectively"
        )

    def proposed_click_text(self, point: Point, geometry: Geometry) -> tuple[str, str, str]:
        """Return (x, y, frame clause) that state a proposed click in the model's own frame."""
        x, y = (format(v, ".10g") for v in to_native(point, self.spec.frame, geometry))
        if self.spec.frame == NORMALIZED:
            return x, y, "x and y are coordinates normalized to [0,1000]"
        return x, y, f"x and y are pixel coordinates in the {geometry.model_width}×{geometry.model_height} input image"

    def stop_strings(self, stage: str) -> tuple[str, ...]:
        """Strings that end generation for a call (kept in the output)."""
        return ()

    # ---- how its output is read ----
    def strict(self, text: str) -> Strict:
        """Strict-format reading: the whole output is exactly one answer in the native format."""
        body = strip_reasoning(text, self.reasoning_tags)
        if self.spec.shape == BOX:
            return strict_box(body)
        try:
            return strict_point(self._native_value(body))
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
            return Strict("invalid", detail=str(error))

    def _native_value(self, body: str) -> Any:
        """Parse the single native answer of a point-output model into a coordinate pair."""
        value = load_json(body)
        if self.spec.click_format.startswith("{"):
            if not isinstance(value, dict) or set(value) != {"x", "y"}:
                raise ValueError("expected one x/y object")
            return [value["x"], value["y"]]
        return value

    def readout(self, text: str, geometry: Geometry) -> Readout:
        """Read the decision of one output (last location or refusal; see `clickwise.readout`)."""
        return read(
            text, frame=self.spec.frame, geometry=geometry, strict=self.strict(text), prose=self.spec.prose_locations
        )


__all__ = ["BOX", "POINT", "Model", "ModelSpec"]
