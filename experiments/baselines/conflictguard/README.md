# ConflictGuard on ClickWise

ConflictGuard ([paper](https://arxiv.org/abs/2609.03438), [code](https://github.com/serein356/ConflictGuard)) adds a
feasibility prompt to the agent prompt and, when a gate on a learned condition direction opens, steers activations along
a refusal direction. This package runs it on the ten 7–9B models with the ClickWise prompt and readout, its directions
and settings refit on the ClickWise calibration split (Supp. C.4). It gives the ConflictGuard points of Fig. 6a, the
comparison in Sec. 5.3, and the ConflictGuard rows of Supp. D.3 (Tab. S11: click accuracy, refusal rates,
Overall, gate open rates). ConflictGuard with its own released prompts and vectors is in `../conflictguard_released/`.

## Method

| method | prompt | steering |
|---|---|---|
| `conflictguard` | the feasibility prompt: vanilla grounding with the refusal sentence replaced by the Critical Thinking instruction | conditional activation steering |
| `conflictguard-prompt-only` | same | none; used by the refit (validation outputs where the gate stays closed) |

The Critical Thinking instruction keeps ConflictGuard's first sentence and states the ClickWise condition with the model's
native refusal: *"Critical Thinking: Always verify if the instruction is logically sound and consistent with the visual
evidence. If the requested action cannot be performed with a single click or tap in the current UI state, you must return
{refusal}."* Everything else (system prompt, image processing, output limit of 256 tokens, readout) is the main protocol.

Steering follows the ConflictGuard paper (its Sec. 4.3–4.4): before generation, one forward pass of the prompt; the gate
opens when the cosine between the last prompt token's hidden state at the output of the condition layer and the condition
direction exceeds the threshold θ. While it is open, the refusal direction scaled by the strength α is added to the input
of every layer of the steering window, at the last prompt token during prefill and at every generated token. The steered calls run on the transformers engine
(`clickwise.engines.hf.HFEngine` with forward hooks, `engine.py`); `steering.py` has the gate and the injection.

## Shipped settings

`settings/<model>/` holds the fitted steering: `vectors.npz` (condition direction and refusal direction, stored as
`behavior`, of every decoder layer, float32) and `steering.json` (the selected settings and the record of the selection).
The runs behind the paper used exactly these files.

| model | condition layer | θ | α | steering window | val accuracy (prompt only → steered) | val gate open |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B | 26 | 0.06 | 6 | 15–27 | 54.8 → 58.6 | 36.6% |
| Qwen3-VL-8B | 32 | 0.1 | 7 | 20–35 | 61.8 → 67.7 | 40.3% |
| InternVL3.5-8B | 33 | 0.08 | 8 | 20–35 | 41.9 → 42.5 | 40.3% |
| Qwen3.5-9B | 25 | 0.08 | 3 | 18–31 | 61.3 → 66.1 | 25.8% |
| GTA1-7B | 20 | 0.15 | 7 | 12–25 | 45.2 → 46.2 | 3.2% |
| Jedi-7B | 20 | 0.15 | 4 | 15–27 | 41.9 → 42.5 | 17.7% |
| UI-Venus-1.5-8B | 18 | 0.1 | 4 | 15–32 | 48.4 → 57.5 | 98.9% |
| GUI-Owl-1.5-8B | 33 | 0.06 | 6 | 15–32 | 50.0 → 62.9 | 28.0% |
| VISTA-9B | 21 | 0.06 | 3 | 18–31 | 50.5 → 53.2 | 6.5% |
| UI-Venus-2-9B | 30 | 0.2 | 1 | 13–28 | 52.7 → 53.8 | 10.8% |

## Run

```bash
python -m experiments.baselines.conflictguard --model qwen3-vl-8b --out runs/conflictguard/qwen3-vl-8b --gpus 0,1,2,3
```

One process per GPU loads the model once (bf16, SDPA) and runs its part of the test set (`--methods` adds
`conflictguard-prompt-only` or `vanilla-grounding` on the same engine). The run folder gets `predictions.jsonl` (`conflictguard`
rows carry the gate record in `gate`), `calls.jsonl` (run cache), `steering.json` (the settings used), `run.json` and
`metrics.json` (`clickwise.scoring` metrics per method; for `conflictguard` also `gate_open`: the share of samples whose
gate opened, overall and per state). A run folder refuses a different steering, so cached calls are never reused across
settings. `--steering DIR` runs another fitted folder, `--limit N` a quick check.

The paper's numbers used transformers 5.8.0 and torch 2.10.0 (`pip install -e ".[baselines]"`). InternVL3.5-8B runs from its
transformers-format checkpoint (`OpenGVLab/InternVL3_5-8B-HF`), the same weights as the checkpoint served with vLLM;
`--model-path` takes a local folder of that checkpoint.

## Refit

`refit/` reproduces the fit for one model; GPU steps take `--chunk k/n` (one process per GPU, `CUDA_VISIBLE_DEVICES`).

```bash
R="python -m experiments.baselines.conflictguard.refit"
for k in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$k $R extract --model qwen3-vl-8b --out refit/qwen3-vl-8b --chunk $k/4 & done; wait
$R combine --model qwen3-vl-8b --out refit/qwen3-vl-8b
for k in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$k $R val --model qwen3-vl-8b --out refit/qwen3-vl-8b --chunk $k/4 & done; wait
$R select --model qwen3-vl-8b --out refit/qwen3-vl-8b
for k in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$k $R verify --model qwen3-vl-8b --out refit/qwen3-vl-8b --chunk $k/4 & done; wait
$R finalize --model qwen3-vl-8b --out refit/qwen3-vl-8b --dest refit/qwen3-vl-8b/settings
```

1. **Split** (`refit/split.json`, fixed): the 450 calibration samples into 264 train and 186 validation samples, by screen,
   so a pair never crosses sides. Validation has 93 Actionable and 31 of each refusal state.
2. **extract**: 132 train pairs on one screen, (Actionable, Missing) by `pair_id` and (Actionable, Blocked or Disabled) by
   `twin_of`. Condition rows: the last prompt token of the ConflictGuard prompt at every layer, conflict and clean sample.
   Refusal-direction rows: the clean prompt continued by the native refusal and by a native click at the screen center,
   averaged over those tokens (the "fixed" behavior strategy of ConflictGuard).
3. **combine**: pairwise-centered PCA per layer (ConflictGuard's `pca_pairwise`), oriented so the positive row projects
   higher. Condition-layer candidates: the three layers with the highest explained variance in L/2 ≤ l ≤ L−2, plus the
   condition layer ConflictGuard reports for the model or its base model. Steering windows: ConflictGuard's two released
   Qwen windows scaled by depth, a = [0.55L, L−1] and b = [0.42L, 0.89L], plus the released window of the model or its
   base when it differs (`refit/grid.yaml`).
4. **val**: on the validation samples, the gate cosines at every candidate layer, the prompt-only outputs, vanilla
   grounding, and the always-on outputs of every (α, window).
5. **select**: with greedy decoding the outcome of any configuration is exact without new generations: always-on where its
   gate opens, prompt-only elsewhere. Grid: candidate layer × window × α × θ ∈ {0.06, 0.08, 0.10, 0.12, 0.15, 0.20}, α ∈
   {4, …, 8} ({1, …, 8} for the Qwen3.5-architecture models, where α = 4 already makes almost every answer a refusal).
   Rule: highest validation accuracy (target clicks on Actionable, refusals on the other states); ties go to the smaller α,
   then the larger θ, then the earlier configuration.
6. **verify** and **finalize**: the selected configuration with the real gate must reproduce the grid outcome on every
   validation sample (output text and gate); finalize then writes `steering.json` and `vectors.npz`.

The shipped settings are the configurations this rule selects on the calibration split.

## Outputs and scoring

Metrics come from `clickwise.scoring`; `summarize.py` adds only the gate open rates. The test-set numbers of the paper
(Supp. D.3, ten-model mean): ConflictGuard Overall 52.7 against 49.0 for vanilla grounding; gate open rates A 20.4%,
M 63.8%, B 29.5%, D 23.1%.
