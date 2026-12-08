# Recovery after refusal

Reproduces Sec. 5.4 (Recovering after Refusal) and Fig. 7, the protocol of Supp. C.5, Supp. D.4 (Tab. S13), and the
recovery-after-refusal columns of Supp. E.6 (Tab. S23).

When a base method refuses, cause identification follows: one more user turn in the conversation that refused asks which
case applies to the target: A. Absent, B. Blocked, C. Disabled, and, after a judge that saw a proposed click, D. Wrong
location. The answer is read like every judgment (first-token label probabilities locally, the last `{"answer": ...}`
object for API models). Blocked leads to the dismiss call, a new grounding call that clicks the dismiss button of the
open pop-up; Disabled leads to the enable call, a new grounding call that clicks the enabler of the target; Absent and
Wrong location keep the refusal. A refusal of the propose call of Ground-then-Judge gets the grounding form of cause
identification.

| method | paper |
|---|---|
| `recovery-after-vanilla-grounding` | Recovered after Vanilla grounding (Tab. S13) |
| `recovery-after-ground-then-judge` | Recovered after Ground-then-Judge (Fig. 7, Tab. S13) |
| `dismiss`, `enable` | the dismiss call and the enable call alone on every sample (the recovery ceiling) |

The base calls are the main-protocol calls, and the dismiss and enable calls inside a pipeline are the calls run alone,
so one run shares them (calls are cached by content).

```bash
python -m experiments.recovery --model qwen3-vl-8b --out runs/recovery/qwen3-vl-8b --gpus 0,1,2,3
python -m experiments.recovery --model claude-haiku-5.5 --out runs/recovery/claude-haiku-5.5   # ANTHROPIC_API_KEY
```

The driver is `clickwise run --import experiments.recovery` with every method above and takes the same options
(`--methods` narrows the set); it adds the recovery summary to `metrics.json`. The summary of a pipeline needs `dismiss`
and `enable` in the same run. The methods also run from `clickwise run` directly, e.g. next to other methods of the same
model.

Outputs in `--out`: `predictions.jsonl` (each row also has `base_refused` and `cause`), `run.json`, and `metrics.json`
with the benchmark metrics per method and, under `recovery`, per pipeline method:

- `confusion`: per state (Blocked, recoverable Disabled and the other Disabled apart) the samples, the base refusals, and
  the named causes.
- `funnel`: pipelines `base`, `recovery`, `recovery-close-only`; dismiss-button hits on Blocked, enabler hits on the 127
  recoverable Disabled samples, refusals on Missing and the other Disabled, the base click accuracy on Actionable,
  clicks on the target or where no click is right, and the hits of the dismiss and enable calls alone.
- `decomposition` (Fig. 7, Tab. S13): on Blocked and recoverable Disabled, `recovered`, `lost_wrong_cause`
  and `lost_not_refused` against `given_hit`, the samples the call for the true cause recovers (recovery ceiling); divide by
  `n` for the table's rates.
- `cause_accuracy`: share of refusals whose cause matches the state (Disabled pools all 814 samples) and the share
  answered Wrong location.
