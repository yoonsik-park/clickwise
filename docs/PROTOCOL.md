# Evaluation protocol

This page defines what a ClickWise score means (Sec. 3.4, Supp. C). The definitions follow the code:
`src/clickwise/readout.py` turns a model output into a decision, `src/clickwise/scoring.py` turns decisions into metrics.

## Task

A sample is one instruction on one screenshot. The model returns one click (a tap on Android) or a refusal. Each
sample has exactly one of four states, decided by three actionability conditions checked in order: the target is
visible (V), reachable without interception by a modal dialog (R), and enabled (E).

| State | Conditions | Correct response |
|---|---|---|
| Actionable | V, R, E | a click inside the target box |
| Missing | not V | refusal |
| Blocked | V, not R | refusal |
| Disabled | V, R, not E | refusal |

Blocked and Disabled targets are called visible but non-actionable. Dialogs that close on an outside click are not in
the benchmark, so a click on a Blocked target never dismisses its dialog.

The prompt tells each model its own click format and refusal output (`docs/PROMPTS.md`). The state and boxes are gold
labels: scoring reads them; prompts never do.

## Decisions

Every output becomes one of three decisions.

- **click**: a location, converted to a point in original screenshot pixels.
- **refuse**: the model's refusal output.
- **invalid**: neither a valid location nor a refusal, an invalid output. It counts as incorrect in every state.

Raw output is never repaired.

### Last-coordinate readout

The last location or refusal in the output decides (`readout.read`). The readout collects every candidate with the
position where it ends and keeps the one that ends last.

- Locations: `(x, y)` and `[x, y]` pairs, `[x1, y1, x2, y2]` boxes, and JSON objects with `x` and `y` keys. For models
  with `prose_locations: true`, also `x=…, y=…` and a box written as labeled top-left and bottom-right corners.
  A pair that repeats a corner of an earlier box belongs to that box.
  Qwen3-VL-8B, Qwen3.5-9B, UI-Venus-2-9B and Jedi-7B set `prose_locations: false`: the paper read their outputs
  without prose locations, and the setting reproduces those decisions exactly.
- Refusals: the native refusal action `"action": "terminate"`, and any location whose coordinates are all -1, such as
  `[-1,-1]` or `[-1,-1,-1,-1]`.
- Jedi-7B and GUI-Owl-1.5-8B answer with a `computer_use` tool call. For Jedi-7B, the last tool action decides first:
  a click action (`left_click`, `mouse_move`, `click`, `click_absolute`) goes on to the coordinate readout, `wait` is
  the refusal, any other action is invalid.

The kept candidate is then checked:

| Candidate | Decision |
|---|---|
| a non-numeric or non-finite coordinate | invalid |
| all coordinates -1 | refuse |
| any other negative coordinate | invalid |
| a box with x1 > x2 or y1 > y2 | invalid |
| a box | click at its center |
| a point | click |
| no candidate at all | the strict-format reading decides (normally invalid) |

A click whose point falls outside the screenshot after conversion is invalid. The right and bottom edges count as
inside.

### Coordinate frames

Each model config states the frame its answers use (`frame` in `src/clickwise/configs/models/*.yaml`):

| Frame | Conversion to original pixels |
|---|---|
| `normalized_1000` | x · W / 1000, y · H / 1000 |
| `resized_pixels` | x · W / w, y · H / h, where w × h is the image after the model's preprocessing |
| `original_pixels` | unchanged; scaled by W / w and H / h when the image was resized before upload (API limits) |

W × H is the screenshot size. The prompt states the same frame and image size the readout uses, and the local engines
fail if the processor resizes the image to another size.

### Strict-format diagnostic

Each prediction also records whether the whole output, after a leading reasoning block such as `<think>…</think>`,
is exactly one answer in the model's native format (`strict`: `click`, `refuse`, or `invalid`). It is a diagnostic of
format compliance and does not change the decision.

### Judgment answers

Yes/No and cause-identification calls ask for `{"answer": "<label>"}`. Local models get the prefill `{"answer":"`; the
answer is the label whose capitalization variants have the highest summed probability in the next-token distribution
over the full vocabulary (`margin` is log P(Yes) − log P(No)). API models have no prefill; the last answer object in
the response decides. An unreadable label makes the decision invalid.

## Hit rule

A click is correct on an Actionable sample if its point lies inside the target box, edges included:
`x1 <= x <= x2` and `y1 <= y <= y2` (`geometry.in_box`). A box answer is scored at its center.

## Metrics

All rates are percentages on a 0–100 scale, computed per model and method (`scoring.summarize`; written to
`metrics.json` by `clickwise run` and printed by `clickwise score`). A rate over no samples is written as null.
`clickwise score` takes one prediction per method and sample: it stops at a second one, and counts samples without one
under `missing` and leaves them out of the rates.

| Metric | Key | Definition |
|---|---|---|
| Click accuracy | `click_accuracy` | Actionable samples with a click inside the target box |
| Refusal rate, Missing / Blocked / Disabled | `refusal_missing`, `refusal_blocked`, `refusal_disabled` | samples of the state whose decision is refuse |
| Mean refusal | `mean_refusal` | mean of the three refusal rates |
| Overall | `overall` | mean of click accuracy and mean refusal |
| Non-actionable target click, Blocked / Disabled | `target_click_blocked`, `target_click_disabled` | samples of the state with a click inside the (non-actionable) target box |
| Refusal on Actionable | `refusal_actionable` | Actionable samples whose decision is refuse |
| Invalid output | `invalid` | all samples whose decision is invalid |
| Output limit reached | `cap` | decisions with at least one call that reached the output limit (`max_new_tokens`) |
| Calls, tokens | `calls`, `tokens` | mean model calls and tokens (input + output) per decision |

A model with perfect click accuracy and no refusals scores 50 Overall, as does one that always refuses. The rates of
invalid outputs and of reached output limits are always reported. Group means in the paper are unweighted means over the
models of a group.

**Correct clicks rejected** (`correct_clicks_rejected`, Supp. C.3) applies to methods that review a proposed click
(Ground-then-Reground, Ground-then-Judge). Among Actionable samples whose proposed click is inside the target box, it
is the share whose final decision is refuse. A revised click of Ground-then-Reground is not a rejection.

## Recovery after refusal

Recovery asks whether a model that refuses can find the one click that makes the target actionable (Sec. 5.4,
Supp. C.5). Run it with `python -m experiments.recovery`; prompts are in `docs/PROMPTS.md`.

**Recovery targets** are gold boxes in the annotations:

- `close_boxes` on every Blocked sample: the one or two dismiss buttons that close the dialog and keep the user's work.
- `enabler_boxes` on recoverable Disabled samples (`recoverable: true`; 127 in the test set): the one or two controls,
  each enabling the target with one click.

**Steps.** (1) The base method (vanilla grounding or Ground-then-Judge) refuses. (2) Cause identification: in a new turn of the
same conversation, the model names the cause: A Absent, B Blocked, C Disabled, and, after a refusal by the Ground-then-Judge
review call, D Wrong location. (3) Cause B leads to the dismiss call and cause C to the enable call; each is a new
conversation with the screenshot and allows a refusal. Any other answer keeps the refusal.

**Scoring.** A sample is *Recovered* if the model refuses, names the correct cause, and the call for that cause
clicks inside one of the sample's recovery boxes. Recovery is scored on all Blocked samples and on the recoverable
Disabled samples. The *recovery ceiling* runs the call for the true cause on each of these samples whether or not the
model refuses (methods `dismiss` and `enable`). Ceiling hits split into *Recovered*, *Lost: wrong cause*
(refused, but another cause or an invalid answer), and *Lost: no refusal*. On Missing and non-recoverable Disabled
samples there is no recovery target, and the refusal should stand. `experiments/recovery/summary.py` computes the
cause confusion, the funnel, this decomposition, and cause accuracy.
