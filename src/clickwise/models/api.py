"""API models: [x,y] in pixels of the image sent, no system prompt, no assistant prefill."""

from __future__ import annotations

from ..geometry import Geometry
from .base import Model
from .registry import register_model


def api_image_size(width: int, height: int, max_edge: int, max_tokens: int) -> tuple[int, int]:
    """Size an image is resized to before upload so that it fits the provider's limit (28-pixel visual tokens)."""

    def fits(w: int, h: int) -> bool:
        tokens = -(-w // 28) * -(-h // 28)
        return -(-w // 28) * 28 <= max_edge and -(-h // 28) * 28 <= max_edge and tokens <= max_tokens

    if fits(width, height):
        return width, height
    if height > width:
        resized_height, resized_width = api_image_size(height, width, max_edge, max_tokens)
        return resized_width, resized_height
    aspect = width / height
    low, high = 1, width
    while low + 1 < high:
        middle = (low + high) // 2
        if fits(middle, max(round(middle / aspect), 1)):
            low = middle
        else:
            high = middle
    return low, max(round(low / aspect), 1)


@register_model("api")
class APIModel(Model):
    """A model served through an API: no assistant prefill, no reasoning tags, the provider's image size."""

    supports_prefill = False
    reasoning_tags = ()

    def geometry(self, width: int, height: int) -> Geometry:
        limit = self.spec.api.get("image_limit", {})
        if "visual_tokens" not in limit:
            return Geometry(width, height, width, height)
        return Geometry(width, height, *api_image_size(width, height, limit["long_edge"], limit["visual_tokens"]))
