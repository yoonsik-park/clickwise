<div align="center">

<h1 align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png" /><img src="assets/logo.png" alt="ClickWise" width="265" height="64" /></picture><br />
  <sub>From Target Presence to Actionability in GUI Grounding</sub>
</h1>

<p align="center">
  <b>Yoonsik Park</b><sup>1</sup>, <b>Doohyuk Jang</b><sup>1</sup>, <b>Hyun Ryu</b><sup>1</sup>, <b>Eunho Yang</b><sup>1</sup>, <b>Joonhyung Park</b><sup>2,&dagger;</sup><br />
  <sup>1</sup>KAIST &nbsp;&middot;&nbsp; <sup>2</sup>Kyung Hee University &nbsp;&middot;&nbsp; <sup>&dagger;</sup>Corresponding author
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.11116"><img src="https://img.shields.io/badge/arXiv-2612.11116-B31B1B?style=flat&logo=arxiv&logoColor=white" alt="arXiv" /></a> <a href="https://yoonsik-park.github.io/clickwise"><img src="https://img.shields.io/badge/Project_Page-ClickWise-175C6E?style=flat&logo=googlechrome&logoColor=white" alt="Project Page" /></a> <a href="https://huggingface.co/datasets/yoonsik-park/clickwise"><img src="https://img.shields.io/badge/Dataset-Hugging_Face-FFB000?style=flat&logo=huggingface&logoColor=black" alt="Hugging Face Dataset" /></a> <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4A5568?style=flat" alt="License: Apache-2.0" /></a>
</p>

<p align="center">
  <b><em>Reliable GUI agents know where to click—and when not to.</em></b>
</p>

</div>

A GUI agent should click a target only if it is visible, reachable, and enabled, and refuse otherwise. **ClickWise** extends GUI grounding from target presence to actionability by testing **Blocked** and **Disabled** targets alongside **Missing** ones across 97 real Ubuntu and Android applications—where GUI-specialized models refuse up to **42%** of Missing instructions, yet at most **2%** of Blocked or Disabled ones. Training-free *Ground-then-Judge* bridges this gap, raising the 15-model mean Overall score from **56.1** to **75.7**; full findings, interactive examples, and the complete leaderboard are on the **[project page](https://yoonsik-park.github.io/clickwise)**.

<p align="center">
  <img src="assets/teaser.png" alt="ClickWise evaluates GUI grounding on actionability" width="100%" />
</p>

<details>
<summary><b>Main Results (15 models on ClickWise test set)</b> — click to expand</summary>
<br />

**Overall** is the unweighted mean of click accuracy on Actionable and the mean refusal rate across Missing, Blocked, and Disabled (all values in %).

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Model</th>
      <th align="center">Vanilla</th>
      <th colspan="3" align="center">Ground-then-Judge</th>
    </tr>
    <tr>
      <th align="right">Overall (&uarr;)</th>
      <th align="right">Overall (&uarr;)</th>
      <th align="right">Click accuracy (&uarr;)</th>
      <th align="right">Mean refusal (&uarr;)</th>
    </tr>
  </thead>
  <tbody>
    <tr><th colspan="5" align="left">Proprietary (3)</th></tr>
    <tr><td align="left">Claude Haiku 5.5</td><td align="right">74.4</td><td align="right"><b>93.3</b></td><td align="right">96.7</td><td align="right">90.0</td></tr>
    <tr><td align="left">Claude Opus 5.5</td><td align="right">84.1</td><td align="right"><b>98.0</b></td><td align="right">98.7</td><td align="right">97.3</td></tr>
    <tr><td align="left">GPT-6.1 Sol</td><td align="right">92.7</td><td align="right"><b>97.2</b></td><td align="right">98.6</td><td align="right">95.8</td></tr>
    <tr><td align="left"><em>Group mean</em></td><td align="right"><em>83.7</em></td><td align="right"><b><em>96.2</em></b></td><td align="right"><em>98.0</em></td><td align="right"><em>94.4</em></td></tr>
    <tr><th colspan="5" align="left">General-purpose (5)</th></tr>
    <tr><td align="left">Qwen2.5-VL-7B</td><td align="right">49.2</td><td align="right"><b>63.0</b></td><td align="right">56.2</td><td align="right">69.7</td></tr>
    <tr><td align="left">Qwen3-VL-8B</td><td align="right">60.8</td><td align="right"><b>76.1</b></td><td align="right">85.3</td><td align="right">66.9</td></tr>
    <tr><td align="left">InternVL3.5-8B</td><td align="right">40.2</td><td align="right"><b>60.0</b></td><td align="right">75.2</td><td align="right">44.8</td></tr>
    <tr><td align="left">Qwen3.5-9B</td><td align="right">52.3</td><td align="right"><b>69.2</b></td><td align="right">90.7</td><td align="right">47.7</td></tr>
    <tr><td align="left">Qwen3.8-27B</td><td align="right">54.6</td><td align="right"><b>86.1</b></td><td align="right">92.2</td><td align="right">80.1</td></tr>
    <tr><td align="left"><em>Group mean</em></td><td align="right"><em>51.4</em></td><td align="right"><b><em>70.9</em></b></td><td align="right"><em>79.9</em></td><td align="right"><em>61.8</em></td></tr>
    <tr><th colspan="5" align="left">GUI-specialized (7)</th></tr>
    <tr><td align="left">GTA1-7B</td><td align="right">42.3</td><td align="right"><b>57.2</b></td><td align="right">81.5</td><td align="right">33.0</td></tr>
    <tr><td align="left">Jedi-7B</td><td align="right">44.0</td><td align="right"><b>69.3</b></td><td align="right">67.5</td><td align="right">71.2</td></tr>
    <tr><td align="left">UI-Venus-1.5-8B</td><td align="right">49.8</td><td align="right"><b>68.9</b></td><td align="right">93.1</td><td align="right">44.7</td></tr>
    <tr><td align="left">GUI-Owl-1.5-8B</td><td align="right">47.4</td><td align="right"><b>68.5</b></td><td align="right">86.6</td><td align="right">50.3</td></tr>
    <tr><td align="left">VISTA-9B</td><td align="right">49.4</td><td align="right"><b>70.8</b></td><td align="right">91.5</td><td align="right">50.2</td></tr>
    <tr><td align="left">UI-Venus-2-9B</td><td align="right">54.6</td><td align="right"><b>81.0</b></td><td align="right">91.7</td><td align="right">70.3</td></tr>
    <tr><td align="left">Holo4-27B</td><td align="right">46.1</td><td align="right"><b>76.2</b></td><td align="right">91.8</td><td align="right">60.7</td></tr>
    <tr><td align="left"><em>Group mean</em></td><td align="right"><em>47.7</em></td><td align="right"><b><em>70.3</em></b></td><td align="right"><em>86.2</em></td><td align="right"><em>54.3</em></td></tr>
    <tr>
      <th align="left">All 15 models (mean)</th>
      <th align="right">56.1</th>
      <th align="right">75.7</th>
      <th align="right">86.5</th>
      <th align="right">64.8</th>
    </tr>
  </tbody>
</table>
</details>

## Quick Start

### Installation

```bash
git clone https://github.com/yoonsik-park/clickwise && cd clickwise
conda create -n clickwise python=3.12 -y && conda activate clickwise
pip install -e ".[vllm]"
```

Optional extras: `[api]` (Anthropic/OpenAI models), `[hf]` (Transformers engine), `[analysis]` (paper analyses), `[baselines]` (ConflictGuard), and `[dev]` (tests, linter, type checker). Combine them as `pip install -e ".[vllm,api,analysis]"`.

### Download and Evaluate

ClickWise evaluates models on 3,473 instruction-screenshot pairs: 868 Actionable, 868 Missing, 923 Blocked, 814 Disabled across 97 real applications (69 Ubuntu, 28 Android), 425 tasks, with 450 further pairs in the calibration split. Recovery annotations provide dismiss buttons for the 923 Blocked samples, enablers for 127 Disabled samples.

```bash
# 1. Download ClickWise (screenshots and annotations, 1.4 GB)
hf download yoonsik-park/clickwise --repo-type dataset --local-dir data/ClickWise

# 2. Run vanilla grounding and Ground-then-Judge (one worker per GPU)
clickwise run --model qwen3-vl-8b --methods vanilla-grounding,ground-then-judge \
    --data data/ClickWise --out runs/qwen3-vl-8b --gpus 0,1

# 3. Score predictions
clickwise score --predictions runs/qwen3-vl-8b/predictions.jsonl --data data/ClickWise
```

`--gpus` shards samples across GPUs and resumes automatically from `calls.jsonl` in `--out` (use a fresh `--out` directory when switching checkpoints or engines).

```bash
clickwise list models        # list configured models
clickwise list methods       # list available methods

# API models read credentials from environment variables (see .env.example)
export ANTHROPIC_API_KEY=...
clickwise run --model claude-haiku-5.5 --methods ground-then-judge --data data/ClickWise --out runs/claude-haiku-5.5
```

## Repository Structure

| Path | Description |
|---|---|
| `src/clickwise/` | Core package: dataset loaders, model registry & YAML configs, vLLM/HF/API engines, prompts, methods, scoring, and CLI |
| `experiments/` | Paper experiments: `feedback`, `recovery`, `direct_recovery`, `baselines` (ConflictGuard, LookAgain), `external`, `ablations`, `analysis` |
| `docs/` | Protocol (`PROTOCOL.md`), dataset schema (`DATASET.md`), model integration (`ADD_A_MODEL.md`), and all prompts (`PROMPTS.md`) |
| `curation/` | Application (`apps.jsonl`) and collection-task (`tasks.jsonl`) metadata |
| `tests/` | CPU unit test suite (prompts, readout, scoring, engines, experiments) |

## Evaluate Your Model

### Add a Model Config

Each model is defined by one YAML file under `src/clickwise/configs/models/` specifying its checkpoint and grounding interface (`frame`: `normalized_1000`, `resized_pixels`, or `original_pixels`, plus click and refusal formats). All evaluation methods then run unchanged.

```yaml
# src/clickwise/configs/models/my-model.yaml
name: my-model
display: My-Model-8B
family: qwen                      # plain point output, no grounding system prompt
engine: vllm
checkpoint: my-org/my-model       # Hugging Face model ID (pin with `revision:` for reproducibility)
frame: normalized_1000
click_format: "[x,y]"
refusal_format: "[-1,-1]"
image: {patch_size: 16, merge_size: 2, min_pixels: 65536, max_pixels: 16777216}
generation: {max_new_tokens: 256, stop_token_ids: [151645, 151643]}
vllm: {dtype: bfloat16, max_model_len: 8192, max_num_seqs: 32, gpu_memory_utilization: 0.85,
       profile_image: [1080, 2400]}
```

For a custom system prompt or output syntax, add a short subclass overriding only the difference (`src/clickwise/models/gta1.py` is a complete 30-line example), set `family: my_family` in the YAML, and pass `--import my_models` to `clickwise run`. See [`docs/ADD_A_MODEL.md`](docs/ADD_A_MODEL.md) for the full extension interface.

```python
# my_models.py
from clickwise.geometry import Geometry
from clickwise.models import Model, register_model


@register_model("my_family")
class MyModel(Model):
    def system_prompt(self, geometry: Geometry) -> str | None:
        return f"Locate UI elements in a {geometry.model_width}x{geometry.model_height} screenshot."
```

### Score External Predictions

`clickwise score` accepts any JSONL file with one line per sample (`decision`: `click`, `refuse`, or `invalid`; `point`: `[x, y]` in original screenshot pixels or `null`; `method`: arbitrary label):

```json
{"id": "cw-00155d4c62a02982", "method": "my-agent", "decision": "refuse", "point": null}
{"id": "cw-cc6707bd86c98297", "method": "my-agent", "decision": "click", "point": [412.0, 1475.5]}
```

```bash
clickwise score --predictions my_predictions.jsonl --data data/ClickWise
```

The scorer outputs click accuracy, refusal rates on Missing/Blocked/Disabled, mean refusal, `overall`, non-actionable target click rates on Blocked and Disabled, and the invalid-output rate.

## Methods & Reproducing Paper Results

All prompting methods share one grounding prompt. Here, *conditions* refers to the three actionability criteria (visible, reachable, enabled). *Ground-then-Judge* grounds first, then asks the model in a second call whether its own proposed click can carry out the instruction, converting `No` into a refusal.

| Method | Paper Ref. | Calls | `--methods` Flag |
|---|---|---:|---|
| Vanilla grounding | Tab. 3 | 1 | `vanilla-grounding` |
| Grounding + cond. | Tab. 3 | 1 | `grounding-with-conditions` |
| Reason-then-Ground | Tab. 3 | 2 | `reason-then-ground` |
| Ground-then-Reground | Tab. 3 | 2 | `ground-then-reground` |
| **Ground-then-Judge (ours)** | Tab. 3 | 2 | `ground-then-judge` |
| Grounding w/o refusal *(propose call)* | App. C.3 | 1 | `grounding-without-refusal` |
| Ground-then-Judge, conditions not stated | App. E.4 | 2 | `ground-then-judge-without-conditions` |
| Judge-then-Ground | App. E.4 | 1–2 | `judge-then-ground` |

Each paper experiment has a dedicated CLI driver (see each `experiments/` subfolder README for setup and options):

```bash
METHODS=vanilla-grounding,grounding-with-conditions,reason-then-ground,ground-then-reground,ground-then-judge,grounding-without-refusal,ground-then-judge-without-conditions,judge-then-ground
```

| Experiment | Paper Item | Command |
|---|---|---|
| Main evaluation | Tab. 2, Fig. 2, Tab. 3, Fig. 5, App. D.1, D.2, E.4 | `clickwise run --model M --methods $METHODS --out runs/main/M` |
| `experiments/feedback` | Fig. 4, App. D.1, E.2 | `python -m experiments.feedback --model M --setting feedback --out runs/M/feedback` |
| `experiments/recovery` | Fig. 7, App. D.4, E.6 | `python -m experiments.recovery --model M --out runs/recovery/M` |
| `experiments/direct_recovery` | App. E.6 | `python -m experiments.direct_recovery --model M --out runs/direct_recovery/M` |
| `experiments/baselines/conflictguard` | Fig. 6, App. D.3 | `python -m experiments.baselines.conflictguard --model M --out runs/conflictguard/M` |
| `experiments/baselines/conflictguard_released` | App. D.3 | `python -m experiments.baselines.conflictguard_released --model qwen3-vl-8b --out runs/conflictguard_released` |
| `experiments/baselines/lookagain` | Fig. 6, App. D.3 | `python -m experiments.baselines.lookagain --split test --out runs/lookagain --gpus 0,1 --venv $VENV --model-path $SNAPSHOT` |
| `experiments/external` | Sec. 5.3, Fig. 6b, App. D.3, E.4 | `python -m experiments.external run --model M --root data/external --out runs/external/M` |
| `experiments/ablations` | Fig. 5, App. D.2, E.1, E.5 | `python -m experiments.ablations --config refusal_bar --model M --out runs/M/refusal_bar` |
| `experiments/analysis` | App. D.2, D.5, E.3, E.4 | `python -m experiments.analysis --predictions runs/main/*/predictions.jsonl runs/main/*/calibration/predictions.jsonl --out results/analysis` |

Every GPU command accepts `--gpus`. `experiments/analysis` also requires calibration runs (`--split calibration --out runs/main/M/calibration`).

## Citation

```bibtex
@article{park2026clickwise,
  title   = {{ClickWise}: From Target Presence to Actionability in {GUI} Grounding},
  author  = {Park, Yoonsik and Jang, Doohyuk and Ryu, Hyun and Yang, Eunho and Park, Joonhyung},
  journal = {arXiv preprint arXiv:2612.11116},
  year    = {2026}
}
```

## License

- **Code:** Licensed under [Apache-2.0](LICENSE).
- **Annotations** (instructions, labels, target boxes, recovery targets): Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Screenshots:** Provided for research use only; rights to third-party interfaces and media remain with their owners.
