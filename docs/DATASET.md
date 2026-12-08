# Dataset

ClickWise has 3,923 samples on 2,249 screenshots from 97 applications (69 Ubuntu, 28 Android) and 425 collection
tasks. A sample is one instruction on one screenshot with one of four states: Actionable, Missing, Blocked, or
Disabled (`docs/PROTOCOL.md`). The field `state` holds this split in the paper's sense; the field `split` names the
partition, the test set or the calibration split. How the samples were built is in `curation/README.md`.

## Layout

Place the dataset folder at `data/ClickWise`, or pass `--data` / set `CLICKWISE_DATA` to its location.

```
ClickWise/
  README.md                              dataset card
  LICENSE                                license terms
  dataset.json                           name, version, and counts per partition and state
  annotations/test.jsonl                 3,473 samples
  annotations/calibration.jsonl          450 samples
  images/ubuntu/<app_id>/<sha256>.png    1,805 screenshots, 1920x1080
  images/android/<app_id>/<sha256>.png   444 screenshots, 1080x2400
  SHA256SUMS                             SHA-256 of dataset.json and of every file in annotations/ and images/
  assets/teaser.png                      figure of the dataset card
  assets/logo.png, assets/logo_dark.png  ClickWise wordmark lockup (light and dark themes)
```

Screenshots are PNG files named by their SHA-256. `SHA256SUMS` covers `dataset.json`, `annotations/` and `images/`;
`README.md`, `LICENSE` and `assets/` are outside it. Verify a download with `sha256sum -c SHA256SUMS` inside the
folder.

## Test set and calibration split

| `split` | Actionable | Missing | Blocked | Disabled | Samples | Screenshots |
|---|---|---|---|---|---|---|
| test | 868 | 868 | 923 | 814 | 3,473 | 2,031 |
| calibration | 225 | 75 | 75 | 75 | 450 | 218 |

The **test** set is the benchmark; every reported number uses it. The **calibration** split calibrates ConflictGuard
(Supp. C.4), and the prompts were developed on a subset of it; no screenshot appears in both. It holds 75 samples per
non-actionable state and 225 Actionable samples, which form 225 same-screen pairs: each Missing sample with the
Actionable instruction it was edited from, and each Blocked or Disabled sample with an added Actionable instruction
for a different control on the same screen, its same-screen counterpart (150 counterparts, marked by `twin_of`).

By platform, the test set has 2,505 Ubuntu and 968 Android samples. 905 of the 923 Blocked test samples come from
Ubuntu, partly because dialogs that close on an outside click, as many Android dialogs do, are excluded. Every
Actionable test sample has a Missing counterpart on the same screenshot (`pair_id`).

## Fields

One JSON object per line. Fields that do not apply to a state are absent.

| Field | Type | Present on | Meaning |
|---|---|---|---|
| `id` | string | all | sample id, `cw-<16 hex>` |
| `split` | string | all | `test` or `calibration` |
| `state` | string | all | the paper's split: `actionable`, `missing`, `blocked`, or `disabled` |
| `instruction` | string | all | the instruction given to the model |
| `image` | string | all | screenshot path relative to the dataset folder |
| `image_sha256` | string | all | SHA-256 of the screenshot file |
| `width`, `height` | int | all | screenshot size in pixels |
| `platform` | string | all | `ubuntu` or `android` |
| `app_id`, `application` | string | all | application id (`app_001` to `app_097`, 97 applications) and name; see `curation/apps.jsonl` |
| `task_id` | string | all | collection task, `<app_id>_s<NN>`, numbered from `s01` within each application; see `curation/tasks.jsonl` |
| `collector` | string | all | collecting agent: `claude_code` (Claude Code with Claude Opus 5.5) or `codex` (Codex with GPT-6.1 Sol) |
| `target_box` | [x1, y1, x2, y2] or null | all | box of the requested element in screenshot pixels; null on Missing |
| `pair_id` | string or null | all | the Actionable/Missing counterpart on the same screenshot |
| `twin_of` | string or null | all | calibration only: the Blocked or Disabled sample of which this added Actionable sample is the same-screen counterpart |
| `edit_type` | string | Missing | how the Actionable instruction was edited: `sibling_function`, `identity_swap`, `ordinal_state`, `other` |
| `near_miss_point` | [x, y] | Actionable with a Missing pair | a reviewed point just outside the target box; the first failed click of the near-miss feedback setting |
| `close_boxes` | list of boxes | Blocked | one or two dismiss buttons that close the dialog and keep the user's work (recovery targets) |
| `recoverable` | bool | Disabled | the sample has an annotated enabler |
| `enabler_boxes` | list of boxes | Disabled | one or two controls, each enabling the target with one click; empty unless `recoverable` |

Boxes are in original screenshot pixels, and a point on the box boundary counts as inside. In the test set, 595
Blocked samples have two dismiss buttons and 328 have one; 127 Disabled samples are recoverable.

Missing edit types in the test set: `sibling_function` 442 (requests a related function absent from the control
group), `identity_swap` 249 (names a similar item absent from the screen), `ordinal_state` 89 (a position or state no
visible item matches), `other` 88.

## Loading

```python
import clickwise

samples = {s.id: s for s in clickwise.load("data/ClickWise", split="test")}
sample = samples["cw-004457d561549a22"]
sample.instruction, sample.state, sample.target_box, sample.image   # image is a Path to the PNG
sample.meta["close_boxes"]                                           # every other field is in meta
```

`clickwise.load(root=None, split="test")` reads `$CLICKWISE_DATA` or `data/ClickWise` when `root` is omitted. The
command-line tools take the same folder with `--data` and `--split`. Other benchmarks plug in through
`clickwise.data.register_dataset`, a function `(root, split) -> list[Sample]`.

## License

The annotations (instructions, labels, boxes, and recovery targets) are licensed under CC BY 4.0. The screenshots are
provided for research use only; rights to third-party interfaces and media shown in them remain with their owners.
The code is licensed under Apache-2.0.
