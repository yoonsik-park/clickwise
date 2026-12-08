# ConflictGuard as released

Runs ConflictGuard ([code](https://github.com/serein356/ConflictGuard), [paper](https://arxiv.org/abs/2609.03438)) on
ClickWise with its released prompts, parsers, steering vectors and settings, unchanged. It gives the rows "ConflictGuard
with its released prompts and steering settings" of Supp. D.3 (Tab. S11) for the two ClickWise models that
have released vectors, Qwen3-VL-8B and UI-Venus-1.5-8B. Our port of ConflictGuard to the ClickWise prompt, calibrated on
the calibration split, is in `../conflictguard/`.

## Released code

The released code is not copied into this repository. Clone it at the commit the paper used:

```bash
git clone https://github.com/serein356/ConflictGuard third_party/ConflictGuard
git -C third_party/ConflictGuard checkout ed445a69533cc6e8405a2e0cfec530a2d97e1712
export CONFLICTGUARD_ROOT=third_party/ConflictGuard   # or pass --upstream
pip install -e ".[baselines]"                         # transformers, torch and qwen-vl-utils of the paper runs
```

ConflictGuard is released under the Apache License 2.0. The driver refuses to run if the clone is at another commit or
has local changes. It imports the released modules as they are: `prepare_conflictgui.load_template` / `adapt_row` (prompt
rendering), the adapters (`parse_output`, `rescale_prediction`, model loading and greedy generation), `MalleableModel` /
`LeashLayer` (steering) and the evaluator's refusal rule (`_normalize_pred_args_for_refusal`). Vector extraction is not
run, so scikit-learn is not needed.

## Setting

The method name in the predictions is `conflictguard-released`. The prompt is the released agent prompt with the
Critical Thinking instruction (the released `feasibility` template); the steering uses the released vectors, θ, α and
layers (`configs/configs.json`). Steering follows the released evaluation script: conditions C1 and C2 at their layers, one threshold, the token-mean
comparison, the rule "if c1 or c2 then B1", no out-of-distribution normalization; at most 256 new tokens, greedy.
Only the instruction and the screenshot reach the model: each sample becomes a ConflictGUI row whose gold fields are empty.

## Decisions and metrics

The released parser reads the action; answers that state the task is impossible count as `terminate(failure)`, as in the
released evaluator. A sample is

- `click`: a click with a coordinate, mapped to original pixels by the released rescaling (`/999`);
- `refuse`: `terminate` with status failure;
- `invalid`: the released parser cannot read the output;
- `term_success`: `terminate` with another status; `other`: any other action (including a click without a coordinate).

Metrics are the ClickWise ones (`clickwise.scoring`), plus the rates of `term_success` and `other`, the gate open rate per
state, a strict-format rate (UI-Venus: one closed `<action>` with balanced parentheses) and the Overall score per platform.
The released prompts are written for mobile agents; ClickWise also has desktop screenshots, so the platform split is
reported.

## Run

```bash
python -m experiments.baselines.conflictguard_released --model qwen3-vl-8b --gpus 0,1 --out runs/conflictguard_released
python -m experiments.baselines.conflictguard_released --model ui-venus-1.5-8b --gpus 2,3 --out runs/conflictguard_released
```

Each GPU loads the model once and runs a data-parallel part of the test set. Outputs in
`<out>/<model>/`: `predictions.jsonl` (decision, click, gate state with the condition similarities, prompt hash, parsed
arguments, raw output), `run.json` (released commit, config entry, method) and `metrics.json`. An
interrupted run resumes.

The reported run used torch 2.10.0, transformers 5.8.0, bfloat16 and SDPA attention (the released adapters ask for
FlashAttention-2 and fall back to the default attention when it is not installed).
