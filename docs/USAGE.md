# Using argus-utils

```
pip install argus-utils      # pure Python, no dependencies
```

Pick the row that matches how your agent calls the model. All of them write the same file ([FORMAT.md](FORMAT.md)).

| how the model is run | what you do |
|---|---|
| a server with an OpenAI-compatible API (vLLM, SGLang, llama.cpp / llama-cpp-python server, Ollama, LM Studio, TGI, LiteLLM proxy, a hosted API) and the agent uses the `openai` Python package (directly, or through LiteLLM, LangChain, ...) | [A. one line, `record_to`](#a-openai-compatible-server) |
| same, but the agent is a program you cannot edit, or runs in another process or container | [B. environment variable](#b-agent-you-cannot-edit-subprocess-container) |
| the model runs inside your own Python process (transformers, vLLM `LLM`, SGLang `Engine`, llama-cpp-python, your own loop) | [C. `log()` after each generation](#c-model-runs-in-your-process) |
| anything else (another language, raw HTTP, another SDK) | [D. write the file yourself](#d-anything-else) |

`record_to` gives every rollout a `rollout_id` (a random hex string). Pass your own to make it meaningful. Declare what you know about the run: `library`, and for the model `revision` (full commit hash), `dtype`, `quantization`, `chat_template`.
They are required: `argus-utils check` reports a missing one, or a `revision` that is not a full 40-character hash, as a problem.

## A. OpenAI-compatible server

Add this before the agent starts, in the process that makes the model calls:

```python
import argus_utils
argus_utils.record_to("rollout.jsonl",
                      rollout_id="task-17-run-3",
                      revision="<full 40-char hf commit hash of the weights>",
                      library="vllm 0.23.0 (server)", dtype="bfloat16", quantization="none", chat_template="default")
```

Everything the `openai` package sends to `/chat/completions` from then on is recorded: `client.chat.completions.create`, `with_raw_response`,
sync, async and streaming, and libraries built on the SDK (LiteLLM, LangChain, Agents SDK). Your code gets the normal responses back, unchanged.
Nothing else about how you start or call the server changes.

If the run uses more than one model, declare each one by name instead of the single `revision=`/`dtype=`/... keys:

```python
argus_utils.record_to("rollout.jsonl", rollout_id="task-17-run-3", library="vllm 0.23.0 (server)",
                      models={"Qwen/Qwen3-1.7B": {"revision": "<hash>", "dtype": "bfloat16", "quantization": "none", "chat_template": "default"},
                              "Qwen/Qwen3-0.6B": {"revision": "<hash>", "dtype": "bfloat16", "quantization": "none", "chat_template": "default"}})
```

Notes:
* The model server does not need any flag or plugin.
* Use one file per rollout. `record_to` makes the path absolute and creates its folder, so a later `os.chdir` does not move the file; it raises an error at once if the path cannot be written, and prints a warning if the file already has lines (a second rollout would be appended).
* If writing fails later (disk full, a value in `env_state` that is not JSON-able), a warning is printed once, recording stops and your agent carries on unchanged. A second warning at exit says the file is incomplete.
* It hooks one internal function of the `openai` package. Capture tests pass on openai 1.6.1 up to 3.x. If a future version breaks the hook,
  `record_to` prints a warning, and at program exit another warning appears if no call was recorded.
* Only `/chat/completions` is recorded. The Responses API is not.
* The server must return reasoning in `reasoning_content` (vLLM: `--reasoning-parser`, SGLang: `--reasoning-parser`) to have it recorded separately.
  Otherwise it stays inside `content`, which is fine.

## B. Agent you cannot edit (subprocess, container)

Install `argus-utils` in the Python environment the agent runs in and set environment variables for its process:

```
ARGUS_BENCH_LOG=/path/rollout.jsonl
ARGUS_BENCH_META='{"rollout_id": "task-17-run-3", "revision": "<hash>", "library": "vllm 0.23.0 (server)", "dtype": "bfloat16", "quantization": "none", "chat_template": "default"}'
```

Use one file per rollout: give every rollout its own `ARGUS_BENCH_LOG` path. Every Python process started with those variables records its `openai` calls to the file (the package ships a `.pth` file that starts the
recording at interpreter start-up). Several processes can write to the same file. Processes that make no model call write nothing.
If several processes write **one rollout**, put the same `rollout_id` in `ARGUS_BENCH_META` for all of them. Otherwise each process makes its own, and `argus-utils check` reports a file that holds several rollouts.
If `ARGUS_BENCH_LOG` cannot be used (bad path, bad `ARGUS_BENCH_META`), each process prints one warning and the agent runs without recording.
This is the same as route A, so the same notes apply.

## C. Model runs in your process

Call `argus_utils.log(messages, output, ...)` after each generation. `messages` is the full chat input the model got; `output` is the generated
text, or a dict `{"content", "reasoning_content", "tool_calls"}`.

```python
argus_utils.record_to("rollout.jsonl", revision="<hash>", library="transformers 5.22 (in-process)", dtype="bfloat16",
                      quantization="none", chat_template="default", rollout_id="task-17-run-3")
```

**transformers**
```python
ids = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
gen = model.generate(**ids, do_sample=True, temperature=0.7, top_p=0.95, top_k=20, max_new_tokens=300)
text = tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
argus_utils.log(messages, text, tools=tools, model="Qwen/Qwen3-1.7B",
                sampling={"temperature": 0.7, "top_p": 0.95, "top_k": 20, "max_tokens": 300})
```

**vLLM offline (`LLM`)**
```python
sp = SamplingParams(temperature=0.7, top_p=0.95, top_k=20, max_tokens=300, seed=7)
out = llm.chat(messages, sp, tools=tools)[0].outputs[0]
argus_utils.log(messages, out.text, tools=tools, model="Qwen/Qwen3-1.7B",
                sampling={"temperature": 0.7, "top_p": 0.95, "top_k": 20, "max_tokens": 300, "seed": 7},
                finish_reason=out.finish_reason)
```

**SGLang `Engine`**
```python
ids = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]
o = engine.generate(input_ids=list(ids), sampling_params={"temperature": 0.7, "top_p": 0.95, "top_k": 20, "max_new_tokens": 300})
argus_utils.log(messages, o["text"], tools=tools, model="Qwen/Qwen3-1.7B",
                sampling={"temperature": 0.7, "top_p": 0.95, "top_k": 20, "max_tokens": 300})
```

**llama-cpp-python (`Llama`)**
```python
r = llm.create_chat_completion(messages=messages, tools=tools, temperature=0.7, top_p=0.95, max_tokens=300)
m = r["choices"][0]["message"]
argus_utils.log(messages, {"content": m.get("content"), "tool_calls": [{"id": t["id"], "name": t["function"]["name"], "arguments": t["function"]["arguments"]} for t in m.get("tool_calls", [])]},
                tools=tools, model="Qwen/Qwen3-1.7B", sampling={"temperature": 0.7, "top_p": 0.95, "max_tokens": 300}, finish_reason=r["choices"][0]["finish_reason"])
```

If your code does not parse tool calls or reasoning, pass the raw generated text as `output`; do not strip or reformat it.
Extra keyword arguments to `log` (such as `finish_reason=`) are written into the record.

## D. Anything else

Write the JSON Lines file yourself. [FORMAT.md](FORMAT.md) is the full specification and has a minimal example. The header needs a unique `rollout_id`, the `canary` string, and `library`, `revision` (full 40-character hash), `dtype`, `quantization` and `chat_template`.

## Several agents

If one run has several agents (a planner and a worker, say), each call must say which agent made it, because two agents can share one model.
A run with one agent needs nothing. Give every agent a short unique name. The package writes the `agent` field on every call and declares each agent in the header
the first time the name appears (with the model of its first call). Pick the way that fits how the agents run:

* **Several agents in one program** (routes A and C): wrap each agent's model calls.
  ```python
  with argus_utils.agent("planner"):
      plan = planner.run(task)
  with argus_utils.agent("worker", parent="planner", role="coder"):      # parent: the agent that spawned it; extra keywords are stored in the header
      worker.run(plan)
  ```
  It works with asyncio (agents run in `asyncio.gather` do not mix, even when their calls interleave) and blocks may be nested; the innermost one counts.
  A new thread does not inherit it: enter `with argus_utils.agent(...)` inside the thread, or start it with `contextvars.copy_context().run(fn)`.
* **One agent per program**: `argus_utils.record_to("rollout.jsonl", agent="worker", agent_parent="planner", ...)` makes every call of this process that agent's.
* **`log()`**: `argus_utils.log(messages, output, model=..., agent="planner")` (and `agent_parent=`) for one call.
* **Each agent is its own process you cannot edit** (route B): put the name in the environment of each process, with the same `ARGUS_BENCH_LOG` file:
  `ARGUS_BENCH_META='{"agent": "worker", "agent_parent": "planner", ...}'`. The agents of all processes are merged in the header.
* **By hand** (route D): write `agent` on every record and the `agents` header line ([FORMAT.md](FORMAT.md#several-agents)).

If both are present, an explicit `log(agent=)` beats the innermost `with argus_utils.agent(...)`, which beats `record_to(agent=)`.

Limit: if several agents run inside **one program you cannot edit** and share one process, the package cannot tell their calls apart. Edit the program to
add the `with` blocks, run the agents in separate processes, or write the `agent` fields yourself.

## Environment state (optional)

If you want to record what the environment looked like at each call, declare it once:

```python
argus_utils.env_state(lambda: {"files": sorted(os.listdir(workdir)), "git_head": git_head()})   # function, called at the start of every model call
argus_utils.env_state({"task": "fix-bug-12"})                                                     # or a fixed value
```

The value ends up as `env_state` on every record. It is evaluated in the process that called `record_to`, so that process must be able to see the
environment (read the files, or ask the sandbox). With route B (environment variables) there is no code to declare it in, so use a function that
reads a state file your harness keeps up to date, or pass `env_state=` to `log`.

To record the state of the environment at the *end* of a run, call `argus_utils.end(state)` (see [SUBMISSION.md](SUBMISSION.md)).

## Check your file

```
argus-utils check rollout.jsonl
rollout.jsonl: 4 calls  {"models": ["Qwen/Qwen3-1.7B"], "calls_extending_previous": 2, "calls_with_new_context (compaction / new thread)": 1}
  OK
```

It reports problems (no messages, empty output, an `agent` that is not declared, a missing or wrong header field such as `revision`, `dtype`, `canary` or `rollout_id`, a file that holds several rollouts, ...), warnings (tool-call arguments that are not valid JSON,
missing sampling settings, a run that ends right after a tool call so its last result is not recorded) and how many calls continue the previous call's input vs. start a new context (compaction, a new conversation, or a
parallel thread). No model and no network needed. Exit code 1 if there are problems.

## What was tested

See [TESTED.md](TESTED.md).
