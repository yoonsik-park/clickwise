# LookAgain-8B (released harness)

Reproduces the LookAgain-8B results of Fig. 6a and the LookAgain row of Supp. D.3 (Tab. S11): the released
model run by its released locate/confirm agent, read as ClickWise decisions.

## Upstream code

The upstream code is not part of this repository. Get it at the pinned commit (Apache-2.0, see its `LICENSE.txt`):

```bash
git clone https://github.com/iLearn-Lab/LookAgain
git -C LookAgain checkout 990094452be49cb897d17f67030da31e81940e89
export LOOKAGAIN_ROOT=$PWD/LookAgain
```

The harness imports the agent (`grounding_agent.agents.sft_tool_call_agent`) and the runner's argument parser and
grounding fallback unchanged, and checks the SHA-256 of every upstream file it uses. The agent arguments come from the
release's refusal-evaluation scripts (`scripts/venus_bench_gd/run_venus_refusal_eval.sh`): five turns, 1,024 new
tokens per call, temperature 0, 512-pixel crops, thinking on, tool choice `auto`, 40 client threads per server.

Environment: the release's `scripts/install_uv_env.sh` (vLLM 0.19.1), plus this repository (`pip install -e .`).
Checkpoint: `renns/lookagain-8b` at revision `567da3a4bc6080d891d09fddbac5a6617373f48a`.

## Run

```bash
python -m experiments.baselines.lookagain --model lookagain-8b --split test --out runs/lookagain \
    --gpus 0,1,2,3 --venv $VENV --model-path $SNAPSHOT
```

`--gpus` starts one server per GPU pair with the release's `scripts/start_server.sh` (tensor parallel 2, bf16, 131,072
context, Qwen3 reasoning parser, Hermes tool parser); only the environment path, the visible GPUs and the port differ.
Servers that are already running can be given with `--api-base http://host:port/v1` (repeatable) instead.
A rerun of the same command continues an interrupted run; samples whose server call failed are run again.

## Decisions

One rule for all four states, without gold labels:

| upstream ending | ClickWise decision |
|---|---|
| `confirm` with status success | click at the center of the last `locate` box |
| `confirm` with status failed | refusal |
| no `confirm` (turn limit, missing tool call after a `locate`) | click at the center of the last `locate` box (the release's grounding fallback) |
| anything else | invalid output |

Boxes are on a [0, 1000] grid; the center is mapped to screenshot pixels and a center outside the screenshot is
an invalid output. `strict` in the predictions counts only a confirmed click or a confirmed refusal as valid.

## Outputs

`predictions.jsonl` (one row per sample, ClickWise fields plus `reason`, `source`, `turns`), `trajectories.jsonl` (every
model call as sent, with images recorded by content hash, and the upstream result), `run.json` (upstream commit and file
hashes, checkpoint revision, agent and server settings, dataset hash) and `metrics.json` (`clickwise.scoring`).
