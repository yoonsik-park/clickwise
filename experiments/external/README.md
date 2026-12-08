# External benchmarks

Reproduces Sec. 5.3 and Fig. 6b, Supp. D.3 (Tab. S12) and the external columns of Supp. E.4 (Tab. S20):
vanilla grounding, Grounding + cond., Ground-then-Judge (with the conditions stated and not stated) and Judge-then-Ground
on four benchmarks that ClickWise does not contain. The methods and prompts are the core ones; this package adds the
dataset adapters, the vLLM memory settings for large screens, and the summary table.

| benchmark | adapter | samples | state | score |
|---|---|---|---|---|
| ScreenSpot-Pro | `screenspot-pro` | 1,581 | Actionable | click accuracy (and refusal rate on valid targets) |
| ScreenSpot-v2 | `screenspot-v2` | 1,272 | Actionable | click accuracy (and refusal rate on valid targets) |
| VenusBench-GD, Refusal Grounding set | `venusbench-gd-refusal` | 899 | Missing | refusal rate |
| OSWorld-G, Refusal subset | `osworld-g-infeasible` | 54 | Missing | refusal rate |

A click is correct when it lies inside the annotated box, edges included. Combined = (mean click accuracy + mean refusal
rate) / 2.

## Data

The benchmarks are not redistributed. Download them into one folder (`--root`) with this layout:

| folder | source | what the adapter reads |
|---|---|---|
| `ScreenSpot-Pro/` | Hugging Face `likaixin/ScreenSpot-Pro` (revision `210e78d3844251110bff86c95835ebd37a6930fa`) | `annotations/*.json`, `images/` |
| `ScreenSpot-v2/` | Hugging Face `OS-Copilot/ScreenSpot-v2` (revision `5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c`); unzip `screenspotv2_image.zip` here | `screenspot_{desktop,mobile,web}_v2.json`, `screenspotv2_image/` |
| `VenusBench-GD/` | Hugging Face `inclusionAI/VenusBench-GD` | `instruction/refusal_grounding.json`, `images/` |
| `OSWorld-G/` | GitHub `xlang-ai/OSWorld-G` (commit `daa6bd8`); the Hugging Face mirror lacks the Refusal subset | `benchmark/OSWorld-G.json`, `benchmark/images/` |

ScreenSpot-v2 boxes are `[x, y, width, height]` and become `[x1, y1, x2, y2]`; ScreenSpot-Pro boxes are used as annotated.
Sample ids: `ssp-<id>`, `ssv2-<platform>-<index>-<hash>`, `vbgd-<index>-<hash>`, `osg-<id>` (hash = first 12 hex digits
of the SHA-256 of `"<image file>\n<instruction>"`).

## Run

```bash
python -m experiments.external run --model qwen3-vl-8b --root data/external --out runs/external/qwen3-vl-8b --gpus 0,1
python -m experiments.external run --model claude-haiku-5.5 --root data/external --out runs/external/claude-haiku-5.5 \
    --methods vanilla-grounding,grounding-with-conditions,ground-then-judge-without-conditions,ground-then-judge
```

Each benchmark gets its own subfolder with `predictions.jsonl`, `calls.jsonl`, `run.json` and `metrics.json`; an
interrupted run resumes. `--benchmarks` selects benchmarks, `--limit N` runs the first N samples of each. `engine.yaml`
raises the vLLM context length and profiling image size for ScreenSpot-Pro and VenusBench-GD (screens up to 6016x3384);
image processing and decoding are the same as on ClickWise.

## Summarize

```bash
python -m experiments.external summarize --root data/external \
    --predictions runs/external/*/*/predictions.jsonl --out results/external
```

Writes `external.csv` (one row per model and method) and `external_mean_ten_models.csv` (unweighted mean of the ten 7–9B
models). Columns: `click_screenspot_pro`, `click_screenspot_v2`, `refused_screenspot_pro`, `refused_screenspot_v2`,
`refusal_venusbench_gd`, `refusal_osworld_g`, `click_mean`, `refusal_mean`, `combined`, and `invalid`.

`external_rejected_clicks.csv` splits the ScreenSpot-Pro instructions that Ground-then-Judge and Judge-then-Ground refuse
by the model's proposed click, the `proposed_point` of its Ground-then-Judge row (Supp. D.3, E.4): `refused`,
`proposed_on_target`, and the shares `on_target` and `off_target` in %. The rows of model `pooled` count the refusals of
the ten 7–9B models together; they are the shares stated in the paper.
