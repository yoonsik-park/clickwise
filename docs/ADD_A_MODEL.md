# Add a model

A model is one YAML file plus, only when its interface differs from a plain point-or-box model, a small wrapper class.
Most Qwen-VL style checkpoints need the YAML file alone.

## 1. Write the config

Model configs live in `src/clickwise/configs/models/<name>.yaml`; the file name is the model name. To keep your
configs outside the package, set `CLICKWISE_CONFIGS` to a folder that holds a `models/` folder. That folder then
replaces the shipped configs, so copy any shipped model you also want to run.

Start from the closest shipped config. This is `qwen3-vl-8b.yaml`:

```yaml
name: qwen3-vl-8b
display: Qwen3-VL-8B
family: qwen
engine: vllm
checkpoint: Qwen/Qwen3-VL-8B-Instruct
revision: 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
frame: normalized_1000
click_format: "[x,y]"
refusal_format: "[-1,-1]"
shape: point
prose_locations: false
image:
  patch_size: 16
  merge_size: 2
  min_pixels: 65536
  max_pixels: 16777216
  processor_kwargs: {}
chat_template_kwargs: {}
generation:
  max_new_tokens: 256
  stop_token_ids: [151645, 151643]
vllm:
  dtype: bfloat16
  max_model_len: 8192
  max_num_seqs: 32
  gpu_memory_utilization: 0.85
  tensor_parallel_size: 1
  profile_image: [1080, 2400]
  trust_remote_code: false
  use_fast_processor: true
hf:
  loader: AutoModelForMultimodalLM
  attention: sdpa
```

Fields (`ModelSpec` in `src/clickwise/models/base.py`):

| Field | Meaning |
|---|---|
| `name` | model name used on the command line; equals the file name |
| `display` | name in tables |
| `family` | registered wrapper class (see step 2): `qwen`, `gta1`, `internvl`, `jedi`, `gui_owl`, `api` |
| `engine` | default engine: `vllm`, `hf` (transformers), or `api` |
| `checkpoint`, `revision` | Hugging Face repository and the exact commit to load |
| `frame` | coordinate frame of the answers: `normalized_1000`, `resized_pixels`, or `original_pixels` (`docs/PROTOCOL.md`) |
| `click_format` | the answer format as the prompt states it, with `x`, `y` (or `x1`, `y1`, `x2`, `y2`) as placeholders |
| `refusal_format` | the refusal output the prompt asks for; use the model's official one where it has one, otherwise -1 coordinates in its own format |
| `shape` | `point`, or `box` for models that answer with a box (scored at its center; the prompt asks for the bounding box) |
| `prose_locations` | `true` lets the readout also count locations written in prose (`x=…, y=…`, labeled corners); default `true` |
| `image` | processor geometry: `patch_size` and `merge_size` give the resize factor, `min_pixels` and `max_pixels` the defaults, `processor_kwargs` the values passed to the processor (they override the defaults). Leave out `patch_size` if the model sees the screenshot unresized |
| `chat_template_kwargs` | passed to the chat template, e.g. `{"enable_thinking": false}` |
| `generation` | `max_new_tokens` for grounding and reasoning calls; `stop_token_ids` must include the tokenizer's end-of-sequence token |
| `vllm` | `vllm.LLM` settings: `dtype`, `max_model_len`, `max_num_seqs`, `gpu_memory_utilization`, `tensor_parallel_size` (also the number of GPUs per worker), `profile_image` (largest image, width and height), `trust_remote_code`, `use_fast_processor`. Optional: `processor_checkpoint` and `processor_revision` to render prompts with another processor, `weights_trust_remote_code`, `image_placeholder`. The `hf` engine also reads `dtype` and `trust_remote_code` from here |
| `hf` | transformers `loader` class and `attention` implementation. Optional: `checkpoint` and `revision` when the transformers engine loads another repository than `checkpoint` (InternVL3.5: its transformers-format weights) |
| `api` | API models only: `provider` (`anthropic`, `openai`, `openrouter`), `model_id`, `max_tokens`, `effort`, `image_limit`, `timeout_seconds`, and provider options (`thinking`, `cache_ttl`, `service_tier`, `image_detail`, `provider_routing`) |

The prompt states the image size the model sees, computed from `image`. The local engines check that the processor
produces exactly that size and stop otherwise, so a wrong `processor_kwargs` cannot pass silently.

## 2. Add a wrapper class if the interface differs

The `qwen` family covers models that answer with a JSON point (`[x,y]`, `{"x":x,"y":y}`) or a JSON box, have no
official system prompt, and read the screenshot through a Qwen-VL style patch grid. Write a wrapper only for what
differs, by overriding one of these methods of `clickwise.models.Model`:

| Difference | Override | Shipped example |
|---|---|---|
| an official grounding system prompt | `system_prompt(geometry)` | `models/gta1.py`, `models/internvl.py` |
| a native answer that is not plain JSON | `_native_value(body)` (strict-format parse of one answer) | `models/gta1.py`: `(x,y)` |
| a refusal action or tool call | `_native_value`, `readout` | `models/tools.py`: Jedi `wait`, GUI-Owl `terminate` |
| a reasoning block other than `<think>` | `reasoning_tags` | `models/tools.py`: Jedi |
| strings that must end generation | `stop_strings(stage)` | `models/tools.py`: Jedi |
| an image size that is not a patch grid | `geometry(width, height)` | `models/api.py` |
| no assistant prefill | `supports_prefill = False` | `models/api.py` |

```python
# my_models.py
from clickwise.geometry import Geometry
from clickwise.models import Model, register_model


@register_model("my_family")
class MyModel(Model):
    def system_prompt(self, geometry: Geometry) -> str | None:
        return f"Locate UI elements in a {geometry.model_width}x{geometry.model_height} screenshot."
```

Set `family: my_family` in the config and pass `--import my_models` to every `clickwise` command so the class is
registered before the config is read. The readout itself (last location or refusal, frame conversion, invalid output) is
shared; a wrapper never re-implements it.

## 3. Check the rendered prompt

Before running on a GPU, print each call as the model will read it and compare it with `docs/PROMPTS.md`:

```bash
clickwise list models
clickwise render-prompt --model my-model --method vanilla-grounding --stage ground
clickwise render-prompt --model my-model --method ground-then-judge --stage propose
clickwise render-prompt --model my-model --method ground-then-judge --stage judge_click --proposed 960,540
clickwise render-prompt --model my-model --method ground-then-judge --stage judge_click --split test --id cw-003eaad0dad2ef15 --proposed 461,161
```

`--stage` is one of `propose`, `ground`, `reason`, `ground_after_reason`, `reground`, `judge_click`,
`judge_instruction`. `--proposed` is in screenshot pixels; the output shows it in the model's frame. Without `--id`,
the sample is a 1920x1080 screenshot with `--instruction`. Check the answer format, the coordinate clause, the image
size, and the system prompt. `clickwise list models` reads the configs alone; with a wrapper class of your own (step 2),
add `--import my_models` to the `render-prompt` and `run` commands.

## 4. Run and score

```bash
clickwise run --model my-model --methods vanilla-grounding,ground-then-judge \
    --data data/ClickWise --out runs/my-model --limit 32                       # smoke test
clickwise run --model my-model --methods vanilla-grounding,ground-then-judge \
    --data data/ClickWise --out runs/my-model --gpus 0,1                       # full test set
clickwise score --predictions runs/my-model/predictions.jsonl --data data/ClickWise
```

`vanilla-grounding` is vanilla grounding, the benchmark protocol (Sec. 3.4); `clickwise list methods`
lists the others. `--gpus` runs one data-parallel worker per GPU group (`tensor_parallel_size` GPUs each);
`--engine hf` uses transformers instead of vLLM; `--model-path` points to a local folder of the weights the engine
loads instead of the Hugging Face cache. API models read their key from `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `OPENROUTER_API_KEY`.

A run folder holds:

| File | Contents |
|---|---|
| `predictions.jsonl` | one row per method and sample: `decision`, `point`, `proposed_point`, `judge`, `margin`, `p_yes`, `calls`, tokens, `cap`, `strict`, and the raw `outputs` of every call |
| `calls.jsonl` | the run cache: every generated response keyed by its request; methods share identical calls, and a rerun into the same folder resumes |
| `run.json` | code version, dataset revision, model revision, prompt hash |
| `metrics.json` | the metrics of `docs/PROTOCOL.md` per method |

Check `invalid` and `cap` in `metrics.json` first: a high rate of invalid outputs usually means the click or refusal
format in the config does not match what the model writes.
