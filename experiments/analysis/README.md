# Analyses of the predictions

Scoring-only analyses of the main-setting predictions (no model calls). They read ClickWise and the
`predictions.jsonl` files of `clickwise run` on the test set and the calibration split. Needs `numpy`.

```bash
python -m experiments.analysis --data data/ClickWise --out results/analysis \
    --predictions runs/main/*/predictions.jsonl runs/main/*/calibration/predictions.jsonl
```

The calibration pairs of `pairs_calibration.csv` need the calibration runs; the other outputs use the test set.

| output | paper item | content |
|---|---|---|
| `pairs_test_missing.csv` | Supp. E.3, Tab. S19 | 868 test pairs of a Missing sample and the Actionable instruction it was rewritten from: pair correct, both refused, neither refused, and the marginals |
| `pairs_calibration.csv` | Supp. E.3, Tab. S19 | calibration pairs: 75 Missing pairs, 75 Blocked and 75 Disabled samples with their Actionable same-screen counterpart (`twin_of`) |
| `pairs_test_screen.csv` | Supp. E.3, Tab. S19 | test Blocked / Disabled and Actionable samples on one screenshot; rule `screen` (primary) averages a screenshot's cross pairs first, `cross` weights every pair, `near` / `far` take one pair per screenshot |
| `pairs_intervals.json` | Supp. E.3 | bootstrap intervals (seed 20261122, 2,000 draws; test Missing difference: seed 0, 10,000 draws) |
| `platform.json` | Supp. D.5, Tab. S14 | click accuracy and refusal rates by state on Ubuntu and Android, per model and group |
| `collector.json` | Supp. D.5, Tab. S15 | Claude Code minus Codex gaps, with the agent rates reweighted to the pooled platform mix of each state; cluster bootstrap over tasks (seed 20261117, 2,000 replicates) |
| `cost.csv` | Supp. D.2, Tab. S10 | calls and input / output tokens per sample |
| `actionable_refusals.csv` | Supp. E.4, Tab. S21 | refusals on Actionable samples, split by whether the model's own Grounding w/o refusal click is correct (correct clicks rejected, wrong clicks refused, precision) |

Pair outcomes: click (Actionable sample hit), refusal (non-actionable sample refused), pair (both), a_refused,
both_refused. Ten-model means average the 7–9B models of `groups.TEN`; intervals are written only when all ten are present.
