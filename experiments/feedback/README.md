# Feedback on ineffective clicks

Tell a model that its click had no effect and ask again (Sec. 4.2). Reproduces Fig. 4, Supp. D.1 (Tab. S8),
and Supp. E.2: Tab. S17 (panel a: the five methods, panel b: the near-miss control) and Tab. S18 (the marker
control).

```bash
python -m experiments.feedback --model qwen3-vl-8b --setting feedback --out runs/qwen3-vl-8b/feedback --gpus 0,1
python -m experiments.feedback --model claude-haiku-5.5 --setting near_miss --out runs/claude-haiku-5.5/near_miss
```

| setting | cohort | round-1 failed click | rounds | location channel |
|---|---|---|---|---|
| `feedback` | Blocked, Disabled (1,737) | fixed point inside the target box (`data/failed_clicks.jsonl`) | up to 3 | coordinates in text |
| `marker` | as `feedback` | as `feedback` | up to 3 (the paper reports round 1) | red rings on the screenshot |
| `near_miss` | Actionable (868) | reviewed point just outside the target box (`near_miss_point` of the dataset) | 1 | coordinates in text |

`feedback` and `marker` run five methods of Tab. 3: vanilla grounding, Grounding + cond., Reason-then-Ground,
Ground-then-Reground and Ground-then-Judge; `near_miss` runs vanilla grounding. `configs/<setting>.yaml` lists them.

How feedback enters a method (`history.py`, sentences in `wording.py`):
- Grounding-format calls and the reasoning call of Reason-then-Ground start with `Feedback: ... had no effect; the screen
  did not change.` The failed clicks are written as integer points in the model's own output notation; the reasoning call
  then ends with the coordinate convention.
- Review calls (Ground-then-Reground, Ground-then-Judge) get `Before this, ...` right after the proposed click. The
  proposed click itself is the main-protocol call, generated without feedback.
- The marker setting draws each failed click as a red ring (`marker.py`) on every call but the proposal; clicks within one ring
  radius share a circle, and the sentences count the circles.

Rounds (`rounds.py`): a sample enters round k + 1 only if round k clicked inside the target box again; that click joins the
failed clicks. The target box selects the failed click and ends the rounds. `data/failed_clicks.jsonl` holds the
round-1 points of the paper: one point per sample, drawn uniformly from the inner half of the target box (center ± 25% of
its width and height), with the draw seeded with the sample's id, so the point is fixed per sample.

Outputs in `--out`: `predictions.jsonl` (one row per method, sample and round, with `round` and the `failed_clicks` shown),
`calls.jsonl` (run cache; rerunning resumes), `markers/` (marked screenshots), `run.json`, and `metrics.json`
(`summary.py`). For the rounds settings, per state and their mean: `refusal_round{k}` refusal in round k,
`refused_by_round{k}` refused in any round up to k, `target_click_round{k}` clicked the target again in round k, all over
the samples of round 1. For the near-miss setting: click accuracy,
refusal, wrong clicks, invalid outputs.
