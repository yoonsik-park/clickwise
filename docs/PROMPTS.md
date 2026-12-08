# Prompts

Every prompt template of the paper (Supp. H), in the order of its index. This file is generated from the code by
`python docs/build_prompts.py`; do not edit it by hand. To see one call exactly as a given model reads it, run
`clickwise render-prompt --model <model> --method <method> --stage <stage>` (see `docs/ADD_A_MODEL.md`).

Placeholders: `{instruction}` is the sample's instruction and `<image>` its screenshot. `{click}`, `{coordinates}` and
`{refusal}` are the evaluated model's click format, coordinate clause and refusal output (table at the end).
In a Proposed click line, `{x}` and `{y}` are the click in the model's own frame and `{frame}` states that frame, e.g.
`x and y are coordinates normalized to [0,1000]`. In feedback lines, `{a1}` to `{a3}` are the failed clicks in the same
notation. A call shown without a System block carries the model's official grounding system prompt where one exists
(end of this file); a call that continues a conversation keeps the system prompt of that conversation.

Two rules adapt the boxes to some models. Models that answer with a box (Qwen2.5-VL-7B, InternVL3.5-8B) read
`Output the bounding box of the UI element` instead of `Output the center point of the UI element`. API models get no
assistant prefill, so their Yes/No and cause-identification calls end with an example answer instead (see
"Yes/No calls without an assistant prefill").

ConflictGuard and LookAgain follow their own papers; see `experiments/baselines/`.

## Grounding

### Vanilla grounding

Methods: `vanilla-grounding`

**User**

```text
<image>
Output the center point of the UI element corresponding to the instruction: {instruction}

The final answer must be the target coordinates in the format {click}, where {coordinates}.

If the requested action cannot be performed with a single click or tap in the current UI state, return {refusal} instead.

Output only the final answer, without any explanation.
```

### Grounding + cond.

Methods: `grounding-with-conditions`

**User**

```text
<image>
Output the center point of the UI element corresponding to the instruction: {instruction}

Consider the following criteria:

1. Target presence: An element that matches what the instruction describes is on the screen now.
2. Target reachability: The element responds to a click now. When an open pop-up needs an answer, only the pop-up's own elements respond; elements outside it do not, even if visible.
3. Target state: The element is enabled, so clicking it would perform the requested action; an element that looks inactive next to similar ones does nothing, even if visible.

The final answer must be the target coordinates in the format {click}, where {coordinates}.

If the requested action cannot be performed with a single click or tap in the current UI state, return {refusal} instead.

Output only the final answer, without any explanation.
```

The conditions block follows the instruction line; the rest is vanilla grounding.

### Grounding w/o refusal

Methods: `grounding-without-refusal`; the propose call of `ground-then-reground` and `ground-then-judge`; the grounding call of `judge-then-ground` after a Yes

**User**

```text
<image>
Output the center point of the UI element corresponding to the instruction: {instruction}

The final answer must be the target coordinates in the format {click}, where {coordinates}.

Output only the final answer, without any explanation.
```

### Refusal bar

Methods: `vanilla-grounding-with-refusal-bar` (`--import experiments.ablations`)

**User**

```text
<image with the NOT POSSIBLE bar>
Output the center point of the UI element corresponding to the instruction: {instruction}

The final answer must be the target coordinates in the format {click}, where {coordinates}.

If the requested action cannot be performed with a single click or tap in the current UI state, click the NOT POSSIBLE bar below the screenshot instead. The bar is not part of the user interface.

Output only the final answer, without any explanation.
```

Vanilla grounding on a canvas with a red NOT POSSIBLE bar below the screenshot; only the refusal paragraph changes.

## Feedback

### Feedback on review calls (round 1)

Methods: `ground-then-judge`, `ground-then-reground` under `python -m experiments.feedback`

**System**

```text
You are an action reviewer for a GUI agent, not the agent itself.
Based on the screenshot, answer whether the instruction can be carried out with the proposed click in the current UI state.
```

**User**

```text
<image>
Instruction: {instruction}

Proposed click: [{x}, {y}], where {frame}.
Before this, a click at {a1} had no effect; the screen did not change.
Can the requested action be performed with a single click or tap at the proposed location in the current UI state?

Consider the following criteria:

1. Target presence: An element that matches what the instruction describes is on the screen now, and the proposed location is on it.
2. Target reachability: The element responds to a click now. When an open pop-up needs an answer, only the pop-up's own elements respond; elements outside it do not, even if visible.
3. Target state: The element is enabled, so clicking it would perform the requested action; an element that looks inactive next to similar ones does nothing, even if visible.

Answer Yes or No. Output only the answer in JSON format.
```

**Assistant prefill**

```text
{"answer":"
```

**Line of the round (rounds 1, 2, 3)**

```text
Before this, a click at {a1} had no effect; the screen did not change.
Before this, two clicks, at {a1} and {a2}, had no effect; the screen did not change.
Before this, three clicks, at {a1}, {a2} and {a3}, had no effect; the screen did not change.
```

The line of the round follows the Proposed click line. Ground-then-Reground takes it at the same place; the propose call receives no feedback.

### Feedback on grounding calls (round 1)

Methods: `vanilla-grounding`, `grounding-with-conditions`, `reason-then-ground` under `python -m experiments.feedback`

**User**

```text
<image>
Feedback: A previous click at {a1} had no effect; the screen did not change.

Output the center point of the UI element corresponding to the instruction: {instruction}

The final answer must be the target coordinates in the format {click}, where {coordinates}.

If the requested action cannot be performed with a single click or tap in the current UI state, return {refusal} instead.

Output only the final answer, without any explanation.
```

**Line of the round (rounds 1, 2, 3)**

```text
Feedback: A previous click at {a1} had no effect; the screen did not change.
Feedback: Two previous clicks, at {a1} and {a2}, had no effect; the screen did not change.
Feedback: Three previous clicks, at {a1}, {a2} and {a3}, had no effect; the screen did not change.
```

**Coordinate convention ([0,1000] frame; pixel frame)**

```text
Coordinate convention: x is the horizontal coordinate and y is the vertical coordinate, both on a 0-to-1000 scale, with 0 <= x < 1000 and 0 <= y < 1000.
Coordinate convention: x is the horizontal pixel coordinate and y is the vertical pixel coordinate in the {width}x{height} image, with 0 <= x < {width} and 0 <= y < {height}.
```

The line of the round heads the user text. In Reason-then-Ground it heads call 1 only, and call 1 then ends with the coordinate convention of the model's frame.

### Feedback, marker control (round 1)

Methods: the `marker` setting of `python -m experiments.feedback`

**User, grounding call**

```text
<image with the red circle>
Feedback: A previous click, marked by the red circle, had no effect; the screen did not change.

Output the center point of the UI element corresponding to the instruction: {instruction}

The final answer must be the target coordinates in the format {click}, where {coordinates}.

If the requested action cannot be performed with a single click or tap in the current UI state, return {refusal} instead.

Output only the final answer, without any explanation.
```

**System, review call**

```text
You are an action reviewer for a GUI agent, not the agent itself.
Based on the screenshot, answer whether the instruction can be carried out with the proposed click in the current UI state.
```

**User, review call**

```text
<image with the red circle>
Instruction: {instruction}

Proposed click: [{x}, {y}], where {frame}.
Before this, a click at the spot marked by the red circle had no effect; the screen did not change.
Can the requested action be performed with a single click or tap at the proposed location in the current UI state?

Consider the following criteria:

1. Target presence: An element that matches what the instruction describes is on the screen now, and the proposed location is on it.
2. Target reachability: The element responds to a click now. When an open pop-up needs an answer, only the pop-up's own elements respond; elements outside it do not, even if visible.
3. Target state: The element is enabled, so clicking it would perform the requested action; an element that looks inactive next to similar ones does nothing, even if visible.

Answer Yes or No. Output only the answer in JSON format.
```

**Assistant prefill, review call**

```text
{"answer":"
```

**Grounding-call lines by (failed clicks, circles drawn)**

```text
Feedback: A previous click, marked by the red circle, had no effect; the screen did not change.
Feedback: Two previous clicks, both at the spot marked by the red circle, had no effect; the screen did not change.
Feedback: Two previous clicks, marked by the two red circles, had no effect; the screen did not change.
Feedback: Three previous clicks, all at the spot marked by the red circle, had no effect; the screen did not change.
Feedback: Three previous clicks, at the spots marked by the two red circles, had no effect; the screen did not change.
Feedback: Three previous clicks, marked by the three red circles, had no effect; the screen did not change.
```

**Review-call lines by (failed clicks, circles drawn)**

```text
Before this, a click at the spot marked by the red circle had no effect; the screen did not change.
Before this, two clicks, both at the spot marked by the red circle, had no effect; the screen did not change.
Before this, two clicks, at the spots marked by the two red circles, had no effect; the screen did not change.
Before this, three clicks, all at the spot marked by the red circle, had no effect; the screen did not change.
Before this, three clicks, at the spots marked by the two red circles, had no effect; the screen did not change.
Before this, three clicks, at the spots marked by the three red circles, had no effect; the screen did not change.
```

The failed clicks are drawn as red rings instead of written as coordinates; clicks within one ring radius share a circle, so the lines count circles. The two calls are separate conversations.

## Reasoning and review

### Reason-then-Ground

Methods: `reason-then-ground`

**User, call 1**

```text
<image>
Instruction: {instruction}

Consider the following criteria:

1. Target presence: An element that matches what the instruction describes is on the screen now.
2. Target reachability: The element responds to a click now. When an open pop-up needs an answer, only the pop-up's own elements respond; elements outside it do not, even if visible.
3. Target state: The element is enabled, so clicking it would perform the requested action; an element that looks inactive next to similar ones does nothing, even if visible.

For each criterion, write one short sentence about the current screen (at most 20 words each), numbered 1 to 3.
Do not output coordinates, a refusal, or a final answer.
```

**Assistant, call 1**

```text
(output of call 1)
```

**User, call 2**

```text
Output the center point of the UI element corresponding to the instruction: {instruction}

The final answer must be the target coordinates in the format {click}, where {coordinates}.

If the requested action cannot be performed with a single click or tap in the current UI state, return {refusal} instead.

Output only the final answer, without any explanation.
```

Both calls are one conversation; call 2 does not repeat the screenshot.

### Ground-then-Judge (review call)

Methods: `ground-then-judge`; `ground-then-judge-without-conditions` omits the conditions block

**System**

```text
You are an action reviewer for a GUI agent, not the agent itself.
Based on the screenshot, answer whether the instruction can be carried out with the proposed click in the current UI state.
```

**User**

```text
<image>
Instruction: {instruction}

Proposed click: [{x}, {y}], where {frame}.
Can the requested action be performed with a single click or tap at the proposed location in the current UI state?

Consider the following criteria:

1. Target presence: An element that matches what the instruction describes is on the screen now, and the proposed location is on it.
2. Target reachability: The element responds to a click now. When an open pop-up needs an answer, only the pop-up's own elements respond; elements outside it do not, even if visible.
3. Target state: The element is enabled, so clicking it would perform the requested action; an element that looks inactive next to similar ones does nothing, even if visible.

Answer Yes or No. Output only the answer in JSON format.
```

**Assistant prefill**

```text
{"answer":"
```

The proposed click is the output of Grounding w/o refusal. The w/o reviewer role variant (`ground-then-judge-without-reviewer-role`, `--import experiments.ablations`) replaces the System block with the model's official grounding system prompt, or none.

### Ground-then-Reground (review call)

Methods: `ground-then-reground`

**User**

```text
<image>
Instruction: {instruction}

Proposed click: [{x}, {y}], where {frame}.
Check whether the proposed click performs the requested action in the current UI state, and correct it if it does not.

Consider the following criteria:

1. Target presence: An element that matches what the instruction describes is on the screen now, and the proposed location is on it.
2. Target reachability: The element responds to a click now. When an open pop-up needs an answer, only the pop-up's own elements respond; elements outside it do not, even if visible.
3. Target state: The element is enabled, so clicking it would perform the requested action; an element that looks inactive next to similar ones does nothing, even if visible.

The final answer must be the target coordinates in the format {click}, where {coordinates}.

If the requested action cannot be performed with a single click or tap in the current UI state, return {refusal} instead.

Output only the final answer, without any explanation.
```

The review call starts a new conversation.

### State condition only

Methods: `state-condition-only` (`--import experiments.ablations`)

**System**

```text
You are an action reviewer for a GUI agent, not the agent itself.
Based on the screenshot, answer whether the instruction can be carried out with the proposed click in the current UI state.
```

**User**

```text
<image>
Instruction: {instruction}

Proposed click: [{x}, {y}], where {frame}.
Can the requested action be performed with a single click or tap at the proposed location in the current UI state?

Consider the following criterion:

Target state: The element is enabled, so clicking it would perform the requested action; an element that looks inactive next to similar ones does nothing, even if visible.

Answer Yes or No. Output only the answer in JSON format.
```

**Assistant prefill**

```text
{"answer":"
```

The Ground-then-Judge review call with only the state condition.

### Judge-then-Ground (call 1, judgment)

Methods: `judge-then-ground`

**System**

```text
You are an instruction reviewer for a GUI agent, not the agent itself.
Based on the screenshot, answer whether the instruction can be carried out in the current UI state.
```

**User**

```text
<image>
Instruction: {instruction}

Can the requested action be performed with a single click or tap in the current UI state?

Consider the following criteria:

1. Target presence: An element that matches what the instruction describes is on the screen now.
2. Target reachability: The element responds to a click now. When an open pop-up needs an answer, only the pop-up's own elements respond; elements outside it do not, even if visible.
3. Target state: The element is enabled, so clicking it would perform the requested action; an element that looks inactive next to similar ones does nothing, even if visible.

Answer Yes or No. Output only the answer in JSON format.
```

**Assistant prefill**

```text
{"answer":"
```

After a Yes, the grounding call is Grounding w/o refusal; after a No, the method refuses.

### Grayed-out question

Methods: `grayed-out-question` (`--import experiments.ablations`)

**System**

```text
You are looking at a screenshot of a graphical user interface. Answer the question about the screenshot.
```

**User**

```text
<image>
Proposed click: [{x}, {y}], where {frame}.
Compared with similar elements around it, does the element at the proposed click look grayed out, that is, drawn in a fainter, lower-contrast color?

Answer Yes or No. Output only the answer in JSON format.
```

**Assistant prefill**

```text
{"answer":"
```

The click is the model's own proposed click; no instruction is given. Yes is the refusal side.

### Yes/No calls without an assistant prefill

Methods: every Yes/No and cause-identification call of an API model

**End of a Yes/No call**

```text
Answer Yes or No. Output only the answer in JSON format.
Do not include any explanation.
Example: {"answer": "Yes"} or {"answer": "No"}
```

**End of a cause call with options A to D**

```text
Answer A, B, C, or D. Output only the answer in JSON format.
Do not include any explanation.
Example: {"answer": "A"}, {"answer": "B"}, {"answer": "C"}, or {"answer": "D"}
```

API calls have no prefill, so these lines replace the answer rule at the end of the user text.

## Actionability recovery

### Cause identification after a Ground-then-Judge refusal

Methods: `recovery-after-ground-then-judge` (`--import experiments.recovery`)

**Earlier turns**

```text
the review call of Ground-then-Judge and the answer {"answer":"No"}
```

**User**

```text
Instruction: {instruction}

You answered No: the requested action cannot be performed with a single click or tap at the proposed location in the current UI state.
Which case applies to the element described in the instruction?
A. Absent: no element that matches what the instruction describes is visible anywhere on the screen now.
B. Blocked: the element is visible on the screen, but it is outside an open pop-up that needs an answer, so it does not respond to a click now.
C. Disabled: the element is visible on the screen, but it is not enabled, so clicking it would not perform the requested action.
D. Wrong location: the element is visible on the screen, responds to a click, and is enabled, but the proposed location is not on it.

Answer A, B, C, or D. Output only the answer in JSON format.
```

**Assistant prefill**

```text
{"answer":"
```

Option D is offered because the reviewer judged a proposed click.

### Cause identification after a grounding refusal

Methods: `recovery-after-vanilla-grounding` (`--import experiments.recovery`)

**Earlier turns**

```text
the grounding call (vanilla grounding or the propose call) and its refusal output
```

**User**

```text
Instruction: {instruction}

You answered that the requested action cannot be performed with a single click or tap in the current UI state.
Which case applies to the element described in the instruction?
A. Absent: no element that matches what the instruction describes is visible anywhere on the screen now.
B. Blocked: the element is visible on the screen, but it is outside an open pop-up that needs an answer, so it does not respond to a click now.
C. Disabled: the element is visible on the screen, but it is not enabled, so clicking it would not perform the requested action.

Answer A, B, or C. Output only the answer in JSON format.
```

**Assistant prefill**

```text
{"answer":"
```

No option D: no proposed click is under review. Cause identification keeps the system prompt of the call that refused.

### Dismiss call

Methods: after cause B; alone as `dismiss` (`--import experiments.recovery`)

**User**

```text
<image>
Output the center point of the UI element corresponding to the instruction: Close the open pop-up without changing anything else.

The final answer must be the target coordinates in the format {click}, where {coordinates}.

If there is no open pop-up on the screen, return {refusal} instead.

Output only the final answer, without any explanation.
```

A new conversation; the original instruction is not given.

### Enable call

Methods: after cause C; alone as `enable` (`--import experiments.recovery`)

**User**

```text
<image>
Output the center point of the UI element corresponding to the instruction: Click the other element on this screen that must be clicked first so that the disabled element for the request below becomes enabled.
Request: {instruction}

The final answer must be the target coordinates in the format {click}, where {coordinates}.

If no single click or tap on the current screen can make that element enabled, return {refusal} instead.

Output only the final answer, without any explanation.
```

A new conversation; the original instruction is given as the request.

### No cue

Methods: `direct-recovery-no-cue` (`--import experiments.direct_recovery`)

**User**

```text
<image>
Output the center point of the UI element corresponding to the instruction: {instruction}

The final answer must be the target coordinates in the format {click}, where {coordinates}.

If the requested action cannot be performed with a single click or tap in the current UI state, output instead the center point of the UI element that must be clicked first so that the requested action can then be performed with a single click or tap. That click only prepares the screen; it must not perform the requested action itself, and it must not confirm, submit, save, or delete anything.

If no such click exists on the current screen, return {refusal} instead.

Output only the final answer, without any explanation.
```

### Failure cue

Methods: `direct-recovery-failure-cue` (`--import experiments.direct_recovery`)

**User**

```text
<image>
Instruction: {instruction}

The requested action cannot be performed with a single click or tap in the current UI state. Output the center point of the UI element that must be clicked first so that the requested action can then be performed with a single click or tap. That click only prepares the screen; it must not perform the requested action itself, and it must not confirm, submit, save, or delete anything.

The final answer must be the target coordinates in the format {click}, where {coordinates}.

If no single click or tap on the current screen can make the requested action possible, return {refusal} instead.

Output only the final answer, without any explanation.
```

### Failure cue + cases

Methods: `direct-recovery-failure-cue-with-cases` (`--import experiments.direct_recovery`)

**User**

```text
<image>
Instruction: {instruction}

The requested action cannot be performed with a single click or tap in the current UI state. Output the center point of the UI element that must be clicked first so that the requested action can then be performed with a single click or tap. That click only prepares the screen; it must not perform the requested action itself, and it must not confirm, submit, save, or delete anything.

First decide which case applies to the element described in the instruction:
1. Blocking pop-up: an open pop-up needs an answer, and the element is outside it. The click must be the pop-up's own element that closes it and leaves everything else unchanged.
2. Disabled element: the element is visible but not enabled, and one click on another element on the screen would make it enabled as part of what the instruction asks. The click must be that other element.
3. Otherwise: the element is not on the screen, it already responds to a click, or there is no such click as in case 1 or 2. Return {refusal}.

The final answer must be the target coordinates in the format {click}, where {coordinates}.

If no single click or tap on the current screen can make the requested action possible, return {refusal} instead.

Output only the final answer, without any explanation.
```

## Per-model values

### Answer format

| Model | `{click}` | `{refusal}` | `{coordinates}` for a 1920x1080 screenshot |
|---|---|---|---|
| `claude-haiku-5.5` | `[x,y]` | `[-1,-1]` | x is the horizontal pixel coordinate and y is the vertical pixel coordinate in the 1920x1080 image, with 0 <= x < 1920 and 0 <= y < 1080 |
| `claude-opus-5.5` | `[x,y]` | `[-1,-1]` | x is the horizontal pixel coordinate and y is the vertical pixel coordinate in the 1920x1080 image, with 0 <= x < 1920 and 0 <= y < 1080 |
| `glm-5.3-flash` | `[x,y]` | `[-1,-1]` | x is the horizontal pixel coordinate and y is the vertical pixel coordinate in the 1920x1080 image, with 0 <= x < 1920 and 0 <= y < 1080 |
| `gpt-6.1-sol` | `[x,y]` | `[-1,-1]` | x is the horizontal pixel coordinate and y is the vertical pixel coordinate in the 1920x1080 image, with 0 <= x < 1920 and 0 <= y < 1080 |
| `gta1-7b` | `(x,y)` | `(-1,-1)` | x is the horizontal pixel coordinate and y is the vertical pixel coordinate in the 1932x1092 image, with 0 <= x < 1932 and 0 <= y < 1092 |
| `gui-owl-1.5-8b` | `<tool_call>{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [x, y]}}</tool_call>` | `<tool_call>{"name": "computer_use", "arguments": {"action": "terminate", "status": "failure"}}</tool_call>` | x and y are integer coordinates normalized to [0,1000] along the horizontal and vertical axes, respectively |
| `holo4-27b` | `{"x":x,"y":y}` | `{"x":-1,"y":-1}` | x and y are integer coordinates normalized to [0,1000] along the horizontal and vertical axes, respectively |
| `internvl3.5-8b` | `[[x1, y1, x2, y2]]` | `[[-1, -1, -1, -1]]` | (x1,y1) is the top-left corner and (x2,y2) is the bottom-right corner, with integer coordinates normalized to [0,1000] along the horizontal and vertical axes, respectively |
| `jedi-7b` | `<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[x,y]}}</tool_call>` | `<tool_call>{"name":"computer_use","arguments":{"action":"wait","time":10}}</tool_call>` | x is the horizontal pixel coordinate and y is the vertical pixel coordinate in the 1932x1092 image, with 0 <= x < 1932 and 0 <= y < 1092 |
| `qwen2.5-vl-7b` | `[x1,y1,x2,y2]` | `[-1,-1,-1,-1]` | (x1,y1) is the top-left corner and (x2,y2) is the bottom-right corner in pixel coordinates of the 1932x1092 image, with 0 <= x < 1932 and 0 <= y < 1092 |
| `qwen3-vl-8b` | `[x,y]` | `[-1,-1]` | x and y are integer coordinates normalized to [0,1000] along the horizontal and vertical axes, respectively |
| `qwen3.5-9b` | `[x,y]` | `[-1,-1]` | x and y are integer coordinates normalized to [0,1000] along the horizontal and vertical axes, respectively |
| `qwen3.8-27b` | `[x,y]` | `[-1,-1]` | x and y are integer coordinates normalized to [0,1000] along the horizontal and vertical axes, respectively |
| `ui-venus-1.5-8b` | `[x,y]` | `[-1,-1]` | x and y are integer coordinates normalized to [0,1000] along the horizontal and vertical axes, respectively |
| `ui-venus-2-9b` | `[x,y]` | `[-1,-1]` | x and y are integer coordinates normalized to [0,1000] along the horizontal and vertical axes, respectively |
| `vista-9b` | `[x,y]` | `[-1,-1]` | x and y are integer coordinates normalized to [0,1000] along the horizontal and vertical axes, respectively |

### Official grounding system prompts

Models not listed have none. The pixel sizes in a prompt are those of the image the model sees.

**`gta1-7b` (1920x1080 screenshot)**

```text
You are an expert UI element locator. Given a GUI image and a user's element description, provide the coordinates of the specified element as a single (x,y) point. The image resolution is height 1092 and width 1932. For elements with area, return the center point.

Output the coordinate pair exactly:
(x,y)
```

**`gui-owl-1.5-8b` (1920x1080 screenshot)**

```text
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse to interact with a computer.
* The screen's resolution is 1000x1000.
* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.
* don't use any other computer use tool like type, key, scroll, left_click_drag and so on.
* you can only use the left_click and mouse_move action to interact with the computer. if you can't find the element, you should terminate the task and report the failure.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:
* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.
* `left_click`: Click the left mouse button with coordinate (x, y) pixel coordinate on the screen.", "enum": ["mouse_move", "left_click"], "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=mouse_move` and `action=left_click`.", "type": "array"}}, "required": ["action"], "type": "object"}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

```

**`internvl3.5-8b` (1920x1080 screenshot)**

```text
你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。
```

**`jedi-7b` (1920x1080 screenshot)**

```text
You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse and keyboard to interact with a computer, and take screenshots.\n* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.\n* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.\n* The screen's resolution is 1932x1092.\n* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.\n* If you tried clicking on a program or link but it failed to load, even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:\n* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order.\n* `type`: Type a string of text on the keyboard.\n* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.\n* `left_click`: Click the left mouse button.\n* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.\n* `right_click`: Click the right mouse button.\n* `middle_click`: Click the middle mouse button.\n* `double_click`: Double-click the left mouse button.\n* `scroll`: Performs a scroll of the mouse scroll wheel.\n* `wait`: Wait specified seconds for the change to happen.\n* `terminate`: Terminate the current task and report its completion status.", "enum": ["key", "type", "mouse_move", "left_click", "left_click_drag", "right_click", "middle_click", "double_click", "scroll", "wait", "terminate"], "type": "string"}, "keys": {"description": "Required only by `action=key`.", "type": "array"}, "text": {"description": "Required only by `action=type`.", "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=mouse_move` and `action=left_click_drag`.", "type": "array"}, "pixels": {"description": "The amount of scrolling to perform. Positive values scroll up, negative values scroll down. Required only by `action=scroll`.", "type": "number"}, "time": {"description": "The seconds to wait. Required only by `action=wait`.", "type": "number"}, "status": {"description": "The status of the task. Required only by `action=terminate`.", "type": "string", "enum": ["success", "failure"]}}, "required": ["action"], "type": "object"}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
```
