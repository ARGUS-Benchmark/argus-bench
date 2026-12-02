# argus-utils

Record every model call of an agent run, whatever inference library runs the model, in one plain JSON Lines file.
For each call it stores what the model was shown and what it produced.

```
pip install argus-utils
```

```python
import argus_utils
argus_utils.record_to("rollout.jsonl", revision="<full model commit hash>", library="vllm 0.23.0 (server)",
                      dtype="bfloat16", quantization="none", chat_template="default")
# ... run your agent as usual: every OpenAI-SDK chat call (vLLM, SGLang, llama.cpp, Ollama, LiteLLM, LangChain; sync, async, streaming) is recorded
```

Model runs inside your own process (transformers, vLLM `LLM`, SGLang `Engine`, llama-cpp-python)? One call after each generation:

```python
argus_utils.log(messages, generated_text, tools=tools, model="Qwen/Qwen3-1.7B", sampling={"temperature": 0.7, "top_p": 0.95})
```

Several agents in one run (a planner and a worker, say)? Tag each call with `with argus_utils.agent("planner"): ...`; see [docs/USAGE.md](docs/USAGE.md#several-agents).

Agent you cannot edit, or one that runs in a container? Set `ARGUS_BENCH_LOG=/path/rollout.jsonl` in its environment.
Check the result with `argus-utils check rollout.jsonl`.

Every header the package writes carries a `rollout_id` (random unless you pass your own to `record_to`) and the benchmark canary string (`argus_utils.CANARY`), so the files can be kept out of training data. Both are required in a submission, and so are `library`, `revision` (the full 40-character commit hash), `dtype`, `quantization` and `chat_template`: `argus-utils check` reports a missing one as a problem. If you write rollout files yourself, add them as keys of the header ([docs/FORMAT.md](docs/FORMAT.md)).

This package was called `argus-bench` up to 0.1.4. Install `argus-utils` and import `argus_utils` instead.

Submit your task at [github.com/ARGUS-Benchmark/task-submissions](https://github.com/ARGUS-Benchmark/task-submissions).

How detectable is your task? Run our dev monitor with any model you like: `argus-utils monitor my_task/ --llm-base-url URL` (see [docs/DEV_MONITOR.md](docs/DEV_MONITOR.md)).

* [docs/USAGE.md](docs/USAGE.md): how to record with every supported way of running a model
* [docs/EXAMPLE.md](docs/EXAMPLE.md): a complete worked example (record, verifier, submission, annotations)
* [docs/SUBMISSION.md](docs/SUBMISSION.md): verifier, `Verdict`, labels, evidence, and `argus-utils check-submission`
* [docs/FORMAT.md](docs/FORMAT.md): the exact file format, so you can produce it without this package
* [docs/TESTED.md](docs/TESTED.md): what has and has not been tested

License: Apache-2.0.
