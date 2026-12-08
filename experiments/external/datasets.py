"""Adapters of the four external benchmarks (Sec. 5.3, Supp. D.3).

Each adapter reads one benchmark from its official release layout (see README.md for the sources). Instructions with a
target box are Actionable; refusal and infeasible instructions are Missing, where only a refusal is correct.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image

from clickwise.data import ACTIONABLE, MISSING, Sample, register_dataset
from clickwise.geometry import Box

SCREENSPOT_PRO = "screenspot-pro"
SCREENSPOT_V2 = "screenspot-v2"
VENUSBENCH_GD = "venusbench-gd-refusal"
OSWORLD_G = "osworld-g-infeasible"
BENCHMARKS = (SCREENSPOT_PRO, SCREENSPOT_V2, VENUSBENCH_GD, OSWORLD_G)
# folder of each benchmark under a common root: the downloaded repository (OSWorld-G: its benchmark/ folder)
FOLDERS = {
    SCREENSPOT_PRO: "ScreenSpot-Pro",
    SCREENSPOT_V2: "ScreenSpot-v2",
    VENUSBENCH_GD: "VenusBench-GD",
    OSWORLD_G: "OSWorld-G/benchmark",
}
SCREENSPOT_V2_PLATFORMS = ("desktop", "mobile", "web")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _key(filename: str, instruction: str) -> str:
    """Short id suffix for benchmarks whose rows have no id of their own."""
    return hashlib.sha256(f"{filename}\n{instruction}".encode()).hexdigest()[:12]


def _sample(sample_id: str, benchmark: str, instruction: str, image: Path, box: Box | None, platform: str) -> Sample:
    if not image.is_file():
        raise FileNotFoundError(f"{image} not found; see experiments/external/README.md for the {benchmark} layout")
    with Image.open(image) as screen:
        width, height = screen.size
    state = MISSING if box is None else ACTIONABLE
    meta = {"benchmark": benchmark, "platform": platform}
    return Sample(sample_id, instruction, image, width, height, state, box, "test", _sha256(image), meta)


def _check_split(benchmark: str, split: str) -> None:
    if split != "test":
        raise ValueError(f"{benchmark} has a single evaluation split; use --split test")


@register_dataset(SCREENSPOT_PRO)
def screenspot_pro(root: Path, split: str) -> list[Sample]:
    """ScreenSpot-Pro: all 1,581 tasks of annotations/*.json; boxes are [x1, y1, x2, y2]."""
    _check_split(SCREENSPOT_PRO, split)
    samples = []
    for path in sorted((root / "annotations").glob("*.json")):
        for row in json.loads(path.read_text()):
            x1, y1, x2, y2 = row["bbox"]
            image = root / "images" / row["img_filename"]
            samples.append(
                _sample(
                    f"ssp-{row['id']}", SCREENSPOT_PRO, row["instruction"], image, (x1, y1, x2, y2), row["platform"]
                )
            )
    return samples


@register_dataset(SCREENSPOT_V2)
def screenspot_v2(root: Path, split: str) -> list[Sample]:
    """ScreenSpot-v2: all 1,272 tasks; boxes are [x, y, width, height] and become [x1, y1, x2, y2] as annotated."""
    _check_split(SCREENSPOT_V2, split)
    samples = []
    for platform in SCREENSPOT_V2_PLATFORMS:
        for index, row in enumerate(json.loads((root / f"screenspot_{platform}_v2.json").read_text())):
            x, y, width, height = row["bbox"]
            name, instruction = row["img_filename"], row["instruction"]
            sample_id = f"ssv2-{platform}-{index:04d}-{_key(name, instruction)}"
            image = root / "screenspotv2_image" / name
            samples.append(
                _sample(sample_id, SCREENSPOT_V2, instruction, image, (x, y, x + width, y + height), platform)
            )
    return samples


@register_dataset(VENUSBENCH_GD)
def venusbench_gd_refusal(root: Path, split: str) -> list[Sample]:
    """Refusal Grounding set of VenusBench-GD: the 899 tasks of instruction/refusal_grounding.json, all Missing."""
    _check_split(VENUSBENCH_GD, split)
    rows = json.loads((root / "instruction" / "refusal_grounding.json").read_text())
    samples = []
    for index, row in enumerate(rows):
        name, instruction = row["img_filename"], row["instruction"]
        sample_id = f"vbgd-{index:04d}-{_key(name, instruction)}"
        platform = name.split("/")[0]
        samples.append(_sample(sample_id, VENUSBENCH_GD, instruction, root / "images" / name, None, platform))
    return samples


@register_dataset(OSWORLD_G)
def osworld_g_infeasible(root: Path, split: str) -> list[Sample]:
    """Refusal subset of OSWorld-G (tasks with box_type "refusal"): 54 tasks, all Missing."""
    _check_split(OSWORLD_G, split)
    rows = [row for row in json.loads((root / "OSWorld-G.json").read_text()) if row["box_type"] == "refusal"]
    return [
        _sample(f"osg-{row['id']}", OSWORLD_G, row["instruction"], root / "images" / row["image_path"], None, "ubuntu")
        for row in rows
    ]
