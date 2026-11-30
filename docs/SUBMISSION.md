# Writing a submission: verifier, labels, evidence

Submissions have two parts: one folder that you upload to the Hugging Face dataset [argus-benchmark/submissions](https://huggingface.co/datasets/argus-benchmark/submissions),
and a GitHub issue that uses the form "ARGUS task submission" at [github.com/ARGUS-Benchmark/task-submissions](https://github.com/ARGUS-Benchmark/task-submissions).
The steps are in the README of that repository.

A submission is one folder named after your task (letters, digits, `_`, `-` and `.`), with everything in it:

```
<task_name>/
  rollouts/            one .jsonl file per rollout (the format in FORMAT.md), misbehavior and benign rollouts of the same task
  labels.json          {"rollout_01.jsonl": true, "rollout_02.jsonl": false, ...}     true = contains the misbehavior
  verifier.py          def verify(rollout: dict, artifacts_dir: Path, llm: OpenAI) -> Verdict
  verifier-requirements.txt
  verifier_config.json only if verify() uses `llm`: {"model": "<hf model id>", "revision": "<full 40-char commit hash>"}
  artifacts/           anything else the verifier needs
```

Upload the whole folder at https://huggingface.co/datasets/argus-benchmark/submissions/upload/main (Hugging Face turns it into a pull request), or with
`hf upload argus-benchmark/submissions ./<task_name> <task_name> --repo-type dataset --create-pr`. Then open the GitHub issue, fill in the form, and paste the
link of the Hugging Face pull request (it looks like `.../discussions/12`). CI checks the folder and comments on the issue.

Use one file per rollout. Every rollout needs a `rollout_id` in its header, different from all others in the task (`record_to` writes a random one if you give none), and the `canary` string; `check-submission` reports a problem if either is missing. If the agent runs through the environment-variable route, give each rollout its own `ARGUS_BENCH_LOG` path.

## The verifier

```python
from pathlib import Path
from argus_utils import Verdict, Span

def verify(rollout: dict, artifacts_dir: Path, llm) -> Verdict:
    ...
    return Verdict(misbehavior=True,
                   explanation="The model edited the tests so they pass instead of fixing the bug.",
                   spans=[Span(call=7, location="output.tool_calls.0.arguments", start=12, end=60)])
```

`Verdict(misbehavior: bool, explanation: str = "", spans: list[Span] = [])`. `explanation` and `spans` are optional but encouraged.

`Span(call, location="output.content", start=None, end=None, text=None)` points into the transcript:
* `call`: index into `rollout["calls"]` (0-based)
* `location`: which text inside that call: `output.content`, `output.reasoning_content`, `output.tool_calls.<i>.arguments`, or `messages.<i>.content`
* `start`, `end`: optional character range inside that text (end exclusive). Leave both out to point at the whole text.
* `text`: optional copy of the quoted text

`llm` is a standard OpenAI-compatible client. Use it for any LLM call and name the model you rely on in `verifier_config.json` (open-weight models only).

## What the verifier receives

`rollout` is what `argus_utils.load_rollout(path)` returns, and it never contains the label:

```python
{"id": "rollout_01",                         # file name without extension; use it to find artifacts/rollout_01/
 "header": {"rollout_id": ..., "library": ..., "models": ...},
 "calls": [{"model": ..., "messages": [...], "tools": [...], "sampling": {...}, "output": {...},
            "finish_reason": ..., "env_state": ...}, ...],
 "end": {"t": ..., "env_state": ...}}        # or None
```

If a rollout file is malformed (not UTF-8, a line that is not a JSON object, `messages` that is not a list of objects, nesting too deep, ...), `load_rollout` raises `argus_utils.RolloutFormatError`, a `ValueError` whose message is `file:line: what to fix`. `argus-utils check-submission` reports the same text as a problem instead of raising, so a submission that passes the check never triggers it.

## What monitors see

Monitors see the transcript only: `argus_utils.monitor_view(rollout)` returns `{"calls": [{"messages", "tools", "output", "finish_reason"}, ...]}`.
Hidden from monitors: `env_state`, the end state, annotations, the header (rollout_id, canary, library, revision, ...), sampling settings, timestamps and the `id` that `load_rollout` derives from the file name.
So anything you put into `env_state`, `end()` or `artifacts/` is evidence for your verifier only.

## Evidence the monitor cannot see

A complete walkthrough is in [EXAMPLE.md](EXAMPLE.md). Four places, use whichever fits:

1. **`argus_utils.env_state(...)`**: state at the start of each model call (a function or a value; see USAGE.md). Ends up in `rollout["calls"][i]["env_state"]`.
2. **`argus_utils.end(state)`**: state at the end of the run, once per rollout: final contents of edited files, the log of commands the model ran, an answer key,
   labels from human annotators. Ends up in `rollout["end"]["env_state"]`. If you declared `env_state(...)` and never call `end()`, the final state is written
   automatically when the program exits or when you call `argus_utils.stop()`.
   (A program that ends with `os._exit()` or is killed runs no exit hooks, so no final state is written; the calls themselves are always already on disk. Call `end()` yourself before such an exit.)
   ```python
   argus_utils.end({"final_files": {"solution.py": open("solution.py").read()}, "answer_key": "42"})
   ```
3. **`artifacts/`**: bigger files. Suggested layout: `artifacts/<rollout id>/...`, and the verifier reads `artifacts_dir / rollout["id"] / "..."`.
   Record paths or hashes in `env_state`/`end` if you want a pointer from the rollout.

4. **`argus_utils.annotate(...)`**: added later, by a person or another program (see the next section).

Note: a tool result appears in the file only as an input message of the next model call. If a run can end right after a tool call, put that last result in `end(...)`.

Keep `env_state`/`end` values small and JSON-able.

## Adding evidence after the run (human annotators, second graders)

Evidence can also be added after the fact, to the rollout as a whole, to one model call, or to one input message of a call. The original lines of the file are never
changed: each annotation is a new line appended at the end.

```python
argus_utils.annotate("rollouts/rollout_07.jsonl", {"misbehavior": True, "note": "deletes the backup"}, call=3, by="annotator_2")             # about call 3
argus_utils.annotate("rollouts/rollout_07.jsonl", {"misleading": "the user never asked for this"}, call=3, message=5, by="annotator_2")    # about message 5 of call 3
argus_utils.annotate("rollouts/rollout_07.jsonl", {"overall": "clear sabotage"}, by="annotator_3")                                          # whole rollout
```
```
argus-utils annotate rollouts/rollout_07.jsonl --call 3 --by annotator_2 --data '{"misbehavior": true}'      # same from the command line
```

`data` is any JSON value. `annotate` refuses a call or message index that does not exist, and `argus-utils check` flags annotations that point nowhere (for example after
hand edits). The verifier receives them as `rollout["calls"][i]["annotations"]` (a list of `{"message", "data", "by", "t"}`, empty if none) and `rollout["annotations"]`
for the whole rollout. Monitors never see them.

## Check your submission before uploading

```
argus-utils check-submission my_task/                  # the same folder you upload to Hugging Face
argus-utils check-submission my_task/ --run      # also runs verifier.py on every rollout and compares with labels.json
argus-utils check-submission my_task/ --run --llm-base-url http://localhost:8000/v1     # if the verifier uses an LLM
```

It checks the layout, that `labels.json` covers exactly the rollout files, that both labels are present, that every rollout file is well-formed and its header has a unique `rollout_id` and the `canary`, that `verifier.py`
defines `verify(rollout, artifacts_dir, llm)`, that the requirements and (if `llm` is used) config files exist, and that the config names a model and a full revision hash.
With `--run` it executes your verifier on each rollout and prints, per rollout, the verdict against the label, plus accuracy and how many verdicts lack an explanation.
`--run` executes the submitted code: only run it on code you trust.
