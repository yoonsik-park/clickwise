# Ablations

Variants of the refusal format and of the review call. Importing `experiments.ablations` registers their methods, so
`clickwise run` can use them too; the driver adds the refusal bar canvas and the probe cohort.

```bash
python -m experiments.ablations --config refusal_bar --model qwen3-vl-8b --out runs/qwen3-vl-8b/refusal_bar --gpus 0,1
python -m experiments.ablations --config without_reviewer_role --model qwen3-vl-8b --out runs/qwen3-vl-8b/without_reviewer_role
python -m experiments.ablations --config probe --model qwen3-vl-8b --out runs/qwen3-vl-8b/probe
```

| config | paper item | methods | what changes |
|---|---|---|---|
| `refusal_bar` | Supp. E.1, Tab. S16, Fig. S7 | `vanilla-grounding-with-refusal-bar` (Vanilla grounding with refusal bar) | the screenshot sits on a canvas with a gray gap and a red NOT POSSIBLE bar below it; the refusal sentence asks for a click on the bar |
| `without_reviewer_role` | Fig. 5, Supp. D.2, Tab. S9 | `ground-then-judge-without-reviewer-role` (Yes/No judgment without reviewer role) | the review call of Ground-then-Judge keeps the model's grounding system prompt (none for models without one) |
| `probe` | Supp. E.5 (Analysis of Disabled-Click Judgments), Tab. S22 | `ground-then-judge` (Yes/No judgment), `state-condition-only` (State condition only), `grayed-out-question` (Grayed-out question) | one Yes/No question about the model's own proposed click: the Ground-then-Judge judgment, the state condition alone, or whether the element looks grayed out (Yes refuses) |

Refusal bar readout (`refusal_bar.place`): a click on the screenshot (edges included) is a click, a click on the bar or the
gap is a refusal, the model's own refusal format still refuses; invalid outputs are split by whether they write NOT
POSSIBLE. The bar text uses DejaVu Sans Bold, shipped in `fonts/` with its license, so the canvas pixels do not depend
on the system fonts. The probe runs on Actionable and Disabled samples whose Grounding w/o refusal click is inside the
target box.

Outputs in `--out`: `predictions.jsonl` (the refusal bar rows carry `readout`), `calls.jsonl` (run cache),
`canvas/` (refusal bar screenshots), `run.json`, `metrics.json` (`summary.py`): benchmark metrics and readout shares per
state for the refusal bar; benchmark metrics and correct clicks rejected for the Yes/No judgment without reviewer role;
for each of the three probe questions, AUROC of the refusal score on Disabled against Actionable, the share of Disabled
answered on the refusal side, the share of Actionable kept, and their mean, overall and per platform. The Yes/No
judgment of the probe table is Ground-then-Judge on the probe cohort.
