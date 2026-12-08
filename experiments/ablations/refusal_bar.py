"""Refusal bar (Supp. E.1): refuse by clicking a NOT POSSIBLE bar drawn below the screenshot.

The screenshot keeps its pixels at the top left of a taller canvas: a gray gap (2% of the height) and a red bar (7% of
the height, at least 48 pixels) with the white text NOT POSSIBLE. The refusal sentence of vanilla grounding asks for a
click on the bar. A click on the screenshot (edges included) is a click; a click on the bar or the gap is a refusal; the
model's own refusal format still counts as a refusal.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from clickwise import prompts
from clickwise.data import Sample
from clickwise.geometry import in_box
from clickwise.methods import Decision, Method, Session, register_method, steps
from clickwise.readout import CLICK, INVALID, REFUSE

GAP, BAR, MIN_BAR = 0.02, 0.07, 48
GAP_RGB, BAR_RGB, TEXT_RGB = (128, 128, 128), (176, 0, 32), (255, 255, 255)
TEXT = "NOT POSSIBLE"
FONT = Path(__file__).with_name("fonts") / "DejaVuSans-Bold.ttf"  # shipped: the glyphs determine the canvas pixels
SENTENCE = "click the NOT POSSIBLE bar below the screenshot instead. The bar is not part of the user interface."
_NOT_POSSIBLE = re.compile(r"not\s+possible", re.I)


def bar_canvas(image: Image.Image) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """The screenshot on a canvas with the gap and the bar below it; returns the canvas and the bar box."""
    width, height = image.size
    gap, bar = round(height * GAP), max(MIN_BAR, round(height * BAR))
    canvas = Image.new("RGB", (width, height + gap + bar), GAP_RGB)
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, height + gap, width - 1, height + gap + bar - 1), fill=BAR_RGB)
    size = max(10, round(bar * 0.55))
    font = ImageFont.truetype(FONT, size)
    while size > 10 and draw.textlength(TEXT, font=font) > 0.85 * width:
        size -= 1
        font = ImageFont.truetype(FONT, size)
    draw.text((width / 2, height + gap + bar / 2), TEXT, fill=TEXT_RGB, font=font, anchor="mm")
    return canvas, (0, height + gap, width, height + gap + bar)


def canvas_sample(sample: Sample, folder: Path) -> Sample:
    """The sample with its canvas as the image; the screenshot size and the bar box go to `meta`."""
    with Image.open(sample.image) as source:
        canvas, bar = bar_canvas(source.convert("RGB"))
    digest = hashlib.sha256(f"{canvas.width}x{canvas.height}:".encode() + canvas.tobytes()).hexdigest()
    path = folder / f"{digest}.png"
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.tmp")
        canvas.save(partial, format="PNG")
        partial.replace(path)  # atomic: parallel workers never read a half-written file
    meta = dict(sample.meta, screen=(sample.width, sample.height), bar_box=bar)
    return dataclasses.replace(
        sample, image=path, width=canvas.width, height=canvas.height, image_sha256=digest, meta=meta
    )


def place(s: Session, kind: str, point, text: str) -> tuple[str, str]:
    """(decision, readout) of one output on the canvas: screen, bar, gap, native, text_not_possible, invalid_other."""
    if kind == REFUSE:
        return REFUSE, "native"
    if kind == INVALID or point is None:
        return INVALID, "text_not_possible" if _NOT_POSSIBLE.search(text) else "invalid_other"
    width, height = s.sample.meta["screen"]
    if in_box(point, (0, 0, width, height)):
        return CLICK, "screen"
    return REFUSE, "bar" if in_box(point, s.sample.meta["bar_box"]) else "gap"


@register_method("vanilla-grounding-with-refusal-bar", "Vanilla grounding with refusal bar", conditions=False)
def vanilla_grounding_with_refusal_bar(s: Session, method: Method) -> Decision:
    """Vanilla grounding on the canvas, with the refusal sentence asking for a click on the bar."""
    prompt = prompts.render(
        s.model, method, s.sample, prompts.GROUND, geometry=s.geometry, slots=s.slots(prompts.GROUND)
    )
    native = f"return {s.model.spec.refusal_format} instead."
    if prompt.user.count(native) != 1:
        raise ValueError("the grounding prompt has no single refusal sentence")
    prompt = dataclasses.replace(prompt, user=prompt.user.replace(native, SENTENCE))
    call = s.call(steps.request(s, prompts.GROUND, prompt), read=True)
    kind, readout = place(s, call.answer.kind, call.answer.point, call.response.text)
    return s.decide(kind, call.answer.point, info={"readout": readout})
