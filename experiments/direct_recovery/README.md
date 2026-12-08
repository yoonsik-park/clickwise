# Direct recovery in one call

Reproduces the direct recovery columns of Supp. E.6 (Tab. S23): *No cue* and *Direct, with a cue*.

One call asks for the click that prepares the screen: the element that must be clicked first so that the requested
action can then be performed, without confirming, submitting, saving or deleting anything. With *no cue* the request
sits in the refusal sentence of the grounding prompt, so nothing says that the instruction fails. With a *failure cue*
the prompt states that the requested action cannot be performed now; *+ cases* adds the three cases to decide first
(blocking pop-up, disabled element, otherwise refuse). All three prompts keep a refusal.

| method | paper |
|---|---|
| `direct-recovery-no-cue` | No cue |
| `direct-recovery-failure-cue` | Failure cue (Direct, with a cue) |
| `direct-recovery-failure-cue-with-cases` | Failure cue + cases (Direct, with a cue) |

```bash
python -m experiments.direct_recovery --model qwen3-vl-8b --out runs/direct_recovery/qwen3-vl-8b --gpus 0,1,2,3
python -m experiments.direct_recovery --model claude-haiku-5.5 --out runs/direct_recovery/claude-haiku-5.5   # ANTHROPIC_API_KEY
```

Outputs in `--out`: `predictions.jsonl`, `run.json`, and `metrics.json` with, under `direct_recovery`, per method:
dismiss-button hits on Blocked (`close_hit`), enabler hits on the 127 recoverable Disabled samples, refusals on Missing and
the other 687 Disabled, click accuracy and false refusals on Actionable, target clicks on Blocked and Disabled, invalid outputs,
and the strict-format counts.
