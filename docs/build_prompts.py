"""Render docs/PROMPTS.md from the prompt code (Supp. H).

Every box is produced by the same functions the methods and experiments call, with placeholders in place of the
instruction, the model's answer format, and the proposed click. Run from the repository root:

    python docs/build_prompts.py           # write docs/PROMPTS.md
    python docs/build_prompts.py --check   # fail if docs/PROMPTS.md is out of date
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from experiments.ablations import probe, refusal_bar  # noqa: E402
from experiments.direct_recovery import methods as direct  # noqa: E402
from experiments.feedback import wording  # noqa: E402
from experiments.recovery import prompts as recovery  # noqa: E402

from clickwise import prompts  # noqa: E402
from clickwise.data import ACTIONABLE, Sample  # noqa: E402
from clickwise.geometry import NORMALIZED, RESIZED, Geometry, Point  # noqa: E402
from clickwise.models import get_model, list_models  # noqa: E402
from clickwise.models.base import Model, ModelSpec  # noqa: E402
from clickwise.prompts import Prompt, Slots  # noqa: E402

OUT = ROOT / "docs" / "PROMPTS.md"
GEOMETRY = Geometry(1920, 1080, 1920, 1080)
SAMPLE = Sample("example", "{instruction}", Path("screenshot.png"), 1920, 1080, ACTIONABLE)
PROPOSED: Point = (0.0, 0.0)  # the placeholder model writes it as {x}, {y}
IMAGE = "<image>"


class Placeholder(Model):
    """A model whose answer format and proposed-click notation are the placeholders of Supp. H."""

    def coordinates_text(self, geometry: Geometry) -> str:
        return "{coordinates}"

    def proposed_click_text(self, point: Point, geometry: Geometry) -> tuple[str, str, str]:
        return "{x}", "{y}", "{frame}"


class PlaceholderAPI(Placeholder):
    """The placeholder model without an assistant prefill, as the API models are called."""

    supports_prefill = False


SPEC = ModelSpec(
    name="placeholder",
    display="",
    family="",
    engine="",
    frame=NORMALIZED,
    click_format="{click}",
    refusal_format="{refusal}",
)
MODEL = Placeholder(SPEC)
API_MODEL = PlaceholderAPI(SPEC)


def session(model: Model = MODEL) -> SimpleNamespace:
    """The parts of a method session that the probe prompts read."""
    return SimpleNamespace(model=model, sample=SAMPLE, geometry=GEOMETRY, slots=lambda stage: Slots())


def render(stage: str, conditions: bool, slots: Slots | None = None, model: Model = MODEL) -> Prompt:
    return prompts.render(model, conditions, SAMPLE, stage, geometry=GEOMETRY, proposed=PROPOSED, slots=slots)


def block(label: str, text: str) -> str:
    return f"**{label}**\n\n```text\n{text}\n```\n"


def messages(prompt: Prompt, suffix: str = "", image: str = IMAGE) -> list[str]:
    """System, user and prefill blocks of one call; `image` is the screenshot line ('' when the turn has none)."""
    tail = f", {suffix}" if suffix else ""
    out = []
    if prompt.system:
        out.append(block("System" + tail, prompt.system))
    out.append(block("User" + tail, f"{image}\n{prompt.user}" if image else prompt.user))
    if prompt.prefill:
        out.append(block("Assistant prefill" + tail, prompt.prefill))
    return out


def box(title: str, used_by: str, parts: list[str], note: str = "") -> str:
    lines = [f"### {title}\n", f"Methods: {used_by}\n", *parts]
    if note:
        lines.append(note + "\n")
    return "\n".join(lines)


def lines_block(label: str, items: list[str]) -> str:
    return block(label, "\n".join(items))


# ---- grounding ---------------------------------------------------------------------------------------------------
def grounding_boxes() -> list[str]:
    vanilla = render(prompts.GROUND, False)
    bar = vanilla.user.replace("return {refusal} instead.", refusal_bar.SENTENCE)
    return [
        box("Vanilla grounding", "`vanilla-grounding`", messages(vanilla)),
        box(
            "Grounding + cond.",
            "`grounding-with-conditions`",
            messages(render(prompts.GROUND, True)),
            "The conditions block follows the instruction line; the rest is vanilla grounding.",
        ),
        box(
            "Grounding w/o refusal",
            "`grounding-without-refusal`; the propose call of `ground-then-reground` and `ground-then-judge`; the "
            "grounding call of `judge-then-ground` after a Yes",
            messages(render(prompts.PROPOSE, False)),
        ),
        box(
            "Refusal bar",
            "`vanilla-grounding-with-refusal-bar` (`--import experiments.ablations`)",
            messages(Prompt(vanilla.system, bar), image="<image with the NOT POSSIBLE bar>"),
            "Vanilla grounding on a canvas with a red NOT POSSIBLE bar below the screenshot; only the refusal "
            "paragraph changes.",
        ),
    ]


# ---- feedback ----------------------------------------------------------------------------------------------------
def feedback_boxes() -> list[str]:
    points = ["{a1}", "{a2}", "{a3}"]
    review = [wording.review_line(points[:k], k) for k in (1, 2, 3)]
    grounding = [wording.grounding_line(points[:k], k).strip() for k in (1, 2, 3)]
    marker_counts = [(1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3)]
    marked_grounding = [wording.grounding_line(None, c, k).strip() for c, k in marker_counts]
    marked_review = [wording.review_line(None, c, k) for c, k in marker_counts]
    conventions = [
        wording.convention(NORMALIZED, 1000, 1000),
        wording.convention(RESIZED, "{width}", "{height}"),  # type: ignore[arg-type]
    ]
    return [
        box(
            "Feedback on review calls (round 1)",
            "`ground-then-judge`, `ground-then-reground` under `python -m experiments.feedback`",
            [
                *messages(render(prompts.JUDGE_CLICK, True, Slots(after_proposed=review[0]))),
                lines_block("Line of the round (rounds 1, 2, 3)", review),
            ],
            "The line of the round follows the Proposed click line. Ground-then-Reground takes it at the same place; "
            "the propose call receives no feedback.",
        ),
        box(
            "Feedback on grounding calls (round 1)",
            "`vanilla-grounding`, `grounding-with-conditions`, `reason-then-ground` under "
            "`python -m experiments.feedback`",
            [
                *messages(render(prompts.GROUND, False, Slots(before=grounding[0] + "\n\n"))),
                lines_block("Line of the round (rounds 1, 2, 3)", grounding),
                lines_block("Coordinate convention ([0,1000] frame; pixel frame)", conventions),
            ],
            "The line of the round heads the user text. In Reason-then-Ground it heads call 1 only, and call 1 then "
            "ends with the coordinate convention of the model's frame.",
        ),
        box(
            "Feedback, marker control (round 1)",
            "the `marker` setting of `python -m experiments.feedback`",
            [
                *messages(
                    render(prompts.GROUND, False, Slots(before=marked_grounding[0] + "\n\n")),
                    "grounding call",
                    "<image with the red circle>",
                ),
                *messages(
                    render(prompts.JUDGE_CLICK, True, Slots(after_proposed=marked_review[0])),
                    "review call",
                    "<image with the red circle>",
                ),
                lines_block("Grounding-call lines by (failed clicks, circles drawn)", marked_grounding),
                lines_block("Review-call lines by (failed clicks, circles drawn)", marked_review),
            ],
            "The failed clicks are drawn as red rings instead of written as coordinates; clicks within one ring radius "
            "share a circle, so the lines count circles. The two calls are separate conversations.",
        ),
    ]


# ---- reasoning and review ----------------------------------------------------------------------------------------
def review_boxes() -> list[str]:
    s = session()
    return [
        box(
            "Reason-then-Ground",
            "`reason-then-ground`",
            [
                *messages(render(prompts.REASON, True), "call 1"),
                block("Assistant, call 1", "(output of call 1)"),
                *messages(render(prompts.GROUND_AFTER_REASON, False), "call 2", image=""),
            ],
            "Both calls are one conversation; call 2 does not repeat the screenshot.",
        ),
        box(
            "Ground-then-Judge (review call)",
            "`ground-then-judge`; `ground-then-judge-without-conditions` omits the conditions block",
            messages(render(prompts.JUDGE_CLICK, True)),
            "The proposed click is the output of Grounding w/o refusal. The w/o reviewer role variant "
            "(`ground-then-judge-without-reviewer-role`, `--import experiments.ablations`) replaces the System block "
            "with the model's official grounding system prompt, or none.",
        ),
        box(
            "Ground-then-Reground (review call)",
            "`ground-then-reground`",
            messages(render(prompts.REGROUND, True)),
            "The review call starts a new conversation.",
        ),
        box(
            "State condition only",
            "`state-condition-only` (`--import experiments.ablations`)",
            messages(probe.criteria(probe.STATE_ONLY)(s, PROPOSED)),
            "The Ground-then-Judge review call with only the state condition.",
        ),
        box(
            "Judge-then-Ground (call 1, judgment)",
            "`judge-then-ground`",
            messages(render(prompts.JUDGE_INSTRUCTION, True)),
            "After a Yes, the grounding call is Grounding w/o refusal; after a No, the method refuses.",
        ),
        box(
            "Grayed-out question",
            "`grayed-out-question` (`--import experiments.ablations`)",
            messages(probe.grayed_out(probe.GRAYED)(s, PROPOSED)),
            "The click is the model's own proposed click; no instruction is given. Yes is the refusal side.",
        ),
        box(
            "Yes/No calls without an assistant prefill",
            "every Yes/No and cause-identification call of an API model",
            [
                block("End of a Yes/No call", prompts.judge_ending(API_MODEL)),
                block("End of a cause call with options A to D", prompts.judge_ending(API_MODEL, tuple("ABCD"))),
            ],
            "API calls have no prefill, so these lines replace the answer rule at the end of the user text.",
        ),
    ]


# ---- actionability recovery --------------------------------------------------------------------------------------
def recovery_boxes() -> list[str]:
    after_judge, _, _ = recovery.cause_identification(MODEL, "{instruction}", prompts.JUDGE_CLICK)
    after_grounding, _, _ = recovery.cause_identification(MODEL, "{instruction}", prompts.GROUND)
    earlier = "Earlier turns"
    return [
        box(
            "Cause identification after a Ground-then-Judge refusal",
            "`recovery-after-ground-then-judge` (`--import experiments.recovery`)",
            [
                block(earlier, 'the review call of Ground-then-Judge and the answer {"answer":"No"}'),
                *messages(after_judge, image=""),
            ],
            "Option D is offered because the reviewer judged a proposed click.",
        ),
        box(
            "Cause identification after a grounding refusal",
            "`recovery-after-vanilla-grounding` (`--import experiments.recovery`)",
            [
                block(earlier, "the grounding call (vanilla grounding or the propose call) and its refusal output"),
                *messages(after_grounding, image=""),
            ],
            "No option D: no proposed click is under review. Cause identification keeps the system prompt of the call "
            "that refused.",
        ),
        box(
            "Dismiss call",
            "after cause B; alone as `dismiss` (`--import experiments.recovery`)",
            messages(recovery.dismiss(MODEL, "{instruction}", GEOMETRY)),
            "A new conversation; the original instruction is not given.",
        ),
        box(
            "Enable call",
            "after cause C; alone as `enable` (`--import experiments.recovery`)",
            messages(recovery.enable(MODEL, "{instruction}", GEOMETRY)),
            "A new conversation; the original instruction is given as the request.",
        ),
        box(
            "No cue",
            "`direct-recovery-no-cue` (`--import experiments.direct_recovery`)",
            messages(direct.render(MODEL, "{instruction}", GEOMETRY)),
        ),
        box(
            "Failure cue",
            "`direct-recovery-failure-cue` (`--import experiments.direct_recovery`)",
            messages(direct.render_cued(MODEL, "{instruction}", GEOMETRY, cases=False)),
        ),
        box(
            "Failure cue + cases",
            "`direct-recovery-failure-cue-with-cases` (`--import experiments.direct_recovery`)",
            messages(direct.render_cued(MODEL, "{instruction}", GEOMETRY, cases=True)),
        ),
    ]


# ---- per-model values --------------------------------------------------------------------------------------------
def model_table() -> str:
    rows = [
        "| Model | `{click}` | `{refusal}` | `{coordinates}` for a 1920x1080 screenshot |",
        "|---|---|---|---|",
    ]
    for name in list_models():
        model = get_model(name)
        geometry = model.geometry(1920, 1080)
        formats = [f"`{model.spec.click_format}`", f"`{model.spec.refusal_format}`"]
        rows.append(f"| `{name}` | " + " | ".join([*formats, model.coordinates_text(geometry)]) + " |")
    return "\n".join(rows) + "\n"


def system_prompts() -> list[str]:
    out = []
    for name in list_models():
        model = get_model(name)
        system = model.system_prompt(model.geometry(1920, 1080))
        if system:
            out.append(block(f"`{name}` (1920x1080 screenshot)", system))
    return out


HEADER = """# Prompts

Every prompt template of the paper (Supp. H), in the order of its index. This file is generated from the code by
`python docs/build_prompts.py`; do not edit it by hand. To see one call exactly as a given model reads it, run
`clickwise render-prompt --model <model> --method <method> --stage <stage>` (see `docs/ADD_A_MODEL.md`).

Placeholders: `{instruction}` is the sample's instruction and `<image>` its screenshot. `{click}`, `{coordinates}` and
`{refusal}` are the evaluated model's click format, coordinate clause and refusal output (table at the end).
In a Proposed click line, `{x}` and `{y}` are the click in the model's own frame and `{frame}` states that frame, e.g.
`x and y are coordinates normalized to [0,1000]`. In feedback lines, `{a1}` to `{a3}` are the failed clicks in the same
notation. A call shown without a System block carries the model's official grounding system prompt where one exists
(end of this file); a call that continues a conversation keeps the system prompt of that conversation.

Two rules adapt the boxes to some models. Models that answer with a box (Qwen2.5-VL-7B, InternVL3.5-8B) read
`Output the bounding box of the UI element` instead of `Output the center point of the UI element`. API models get no
assistant prefill, so their Yes/No and cause-identification calls end with an example answer instead (see
"Yes/No calls without an assistant prefill").

ConflictGuard and LookAgain follow their own papers; see `experiments/baselines/`.
"""


def build() -> str:
    sections = [
        HEADER,
        "## Grounding\n",
        *grounding_boxes(),
        "## Feedback\n",
        *feedback_boxes(),
        "## Reasoning and review\n",
        *review_boxes(),
        "## Actionability recovery\n",
        *recovery_boxes(),
        "## Per-model values\n",
        "### Answer format\n",
        model_table(),
        "### Official grounding system prompts\n",
        "Models not listed have none. The pixel sizes in a prompt are those of the image the model sees.\n",
        *system_prompts(),
    ]
    return "\n".join(sections).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if docs/PROMPTS.md differs from the code")
    args = parser.parse_args()
    text = build()
    if args.check:
        if not OUT.is_file() or OUT.read_text() != text:
            print(f"{OUT.relative_to(ROOT)} is out of date; run python docs/build_prompts.py", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
