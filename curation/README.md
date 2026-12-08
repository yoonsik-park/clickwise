# How ClickWise was built

Every label of ClickWise must be correct in the running application and determinable from the screenshot. The
construction has five stages; the paper gives the details in Sec. 3.2–3.3 and Supp. A–B.

## Stages

**1. Collection in running applications.** Two coding agents, Claude Code with Claude Opus 5.5 (326 tasks) and Codex
with GPT-6.1 Sol (99 tasks), both at high reasoning effort, carry out 425 tasks across 97 applications. Each task card
gives a user goal, a starting state, and prepared work files. While working through the task, the agent records
instructions for controls it meets on different screens, takes each target box from the accessibility tree, and
checks it against the screenshot.

**2. Labels of the four states.** Live probes, clicks in the running application, verify the Blocked and Disabled
candidates.
- *Actionable*: the target is visible, reachable, and enabled.
- *Blocked*: the agent opens a dialog behind which the target stays visible. In the live probe, a click on the target
  must leave the dialog open without triggering the requested action, and clicks on two blank points outside the
  dialog must not dismiss it; dialogs that close on an outside click are excluded. After dismissal, the target must be
  actionable at the same box.
- *Disabled*: the accessibility tree marks the control disabled, and in a live probe a click on it must leave it
  inactive. A grayed-out look alone is not enough.
- *Missing*: the agent rewrites an Actionable instruction on the same screenshot, changing as few words as possible, so
  that it requests a plausible but absent element. Four edit types: sibling function (442 test samples), identity swap
  (249), ordinal or state (89), and other (88). An edit is kept only if no single navigation click, such as opening a
  menu, would reveal the element.

**3. Review.** Two reviewer agents, the same two models at high reasoning effort, examine every candidate
independently in fresh contexts. Each sees only the screenshot and the instruction and flags any doubt about the label,
instruction, or box. A human reviewer then checks every candidate, including those both agents accept, and keeps,
revises, or discards it. A Disabled sample is kept only if the screenshot alone shows that the control is disabled:
889 of 1,003 Disabled candidates are retained.

**4. Recovery targets.** For Blocked samples, each candidate dismiss button (Close, Cancel, the title-bar X) is tested
from the same blocked state and annotated only if it closes the dialog, restores actionability, and keeps the user's
work; each of the 923 Blocked test samples has one or two. For Disabled samples, the two reviewer agents independently
look for an enabler, a control that activates the target with one click without opening another dialog or asking for
a value; a human reviewer decides, and every retained enabler is verified with one click in the running application.
127 Disabled test samples from 31 applications have one.

**5. Independent verification.** Five annotators, graduate students in AI not involved in the construction, verify the
same 200 test samples (50 per split, from 50 distinct applications per split) and 90 recovery targets. They see the
instruction and the marked screenshot, not the running application; only Yes counts as a pass.

| Item | Items | Pass rate (%) |
|---|---|---|
| Actionable | 50 | 96.4 |
| Missing | 50 | 90.8 |
| Blocked | 50 | 99.6 |
| Disabled | 50 | 100.0 |
| All labels | 200 | 96.7 |
| Dismiss buttons | 50 | 100.0 |
| Enablers | 40 | 98.0 |
| All recovery targets | 90 | 99.1 |

The result is 3,473 test samples on 2,031 screenshots and a separate calibration split of 450 samples
(`docs/DATASET.md`).

## Collection environment

| Platform | Environment | Screen | Applications | Tasks |
|---|---|---|---|---|
| Ubuntu | Ubuntu 22.04 virtual machine (the OSWorld image) | 1920x1080 | 69 | 278 |
| Android | Android 13 emulator | 1080x2400 | 28 | 147 |

Ubuntu applications come from the Ubuntu 22.04 archive, Flathub, Snap, PyPI, vendor packages, or official release
builds; Android applications are preinstalled in the emulator image or installed from their APKs. The applications
include web browsers. `apps.jsonl` records the build and install source of each.

## Files

`apps.jsonl`: one line per application (97).

| Field | Meaning |
|---|---|
| `app_id` | id used in the dataset (`app_001` to `app_097`) |
| `name` | application name |
| `platform` | `ubuntu` or `android` |
| `version` | build recorded during collection; two builds, each with its source, when the two agents installed the application separately; null when none was recorded |
| `version_exact` | true if `version` is a build readout (package version, `versionName`, About dialog, install log); false for a release series |
| `source` | install source (archive package, Flathub id, APK, preinstalled package name) |
| `tasks` | number of collection tasks |
| `samples` | released samples in the test set and the calibration split, `{"test": n, "calibration": n}` |

`tasks.jsonl`: one line per collection task (425).

| Field | Meaning |
|---|---|
| `task_id` | id used in the dataset (`<app_id>_s<NN>`, numbered from `s01` within each application) |
| `app_id` | application of the task |
| `platform` | `ubuntu` or `android` |
| `title` | the task goal, in English |
| `samples` | released samples per partition and state, `{"test": {...}, "calibration": {...}}`; keyed by state (`actionable`, `missing`, `blocked`, `disabled`) |

Both files list an application or task only if at least one released sample refers to it. They join the dataset
annotations on `app_id` and `task_id`.
