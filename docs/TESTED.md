# What has been tested

Tested means: run for real against the library or server, and the resulting file passed `argus-utils check` and contained the expected content.

| way to run the model | route | status |
|---|---|---|
| vLLM 0.11 server (sync, stream, async, tool calls, compaction) | A (`record_to`) | tested |
| llama-cpp-python server | A | tested |
| Ollama 0.40 server (tool call with reasoning, streaming) | A | tested |
| LiteLLM in front of a server (sync, stream) | A | tested (async not tried) |
| agent in a separate process, `ARGUS_BENCH_LOG` environment variable | B | tested with a mock server in a clean install of the wheel; not yet in a real container |
| transformers in-process | C (`log`) | tested |
| vLLM offline `LLM`, llama-cpp-python in-process | C | tested earlier; the snippets in USAGE.md were retyped and not re-run |
| SGLang 0.5.5 server (tool call with reasoning split, stream, async, compaction, `env_state`, and an agent in a subprocess via `ARGUS_BENCH_LOG`) | A, B | tested (openai 2.6.1 on the client side) |
| SGLang 0.5.5 `Engine` in-process | C (`log`) | tested |
| several agents (`argus_utils.agent`, `record_to(agent=)`, `log(agent=)`, `ARGUS_BENCH_META` `agent`) | A, B, C, D | tested with a mock OpenAI server and mocked transports (sync, async, streaming, `asyncio.gather` with interleaved calls, nested blocks, threads, two separate processes writing one file, hand-written files), plus the validation rules, `monitor_view`, and `check-submission` with a verifier that reads `agent`. Not tried against a real multi-agent framework |
| dev monitor (`argus-utils monitor`: prompt `cotrh_v2`, any OpenAI-compatible model) | | tested against a fake OpenAI-compatible server (input building, parsing, retries on 429/5xx, metrics, the CLI end to end including the first-listed-model default and OPENAI_API_KEY). The prompt itself was run for real with Gemini 3.8 Flash (through Vertex AI, a route since removed) on 32 one-call rollouts, all scored; the current `--llm-base-url` route has not been run against a real hosted endpoint |
| Responses API, non-Python clients, SDKs other than `openai` | | not supported (write the file yourself, see FORMAT.md) |

`openai` package versions: the capture tests pass on 1.6.1, 1.12.0, 1.30.5, 1.54.5, 1.82.0, 1.109.1, 2.0.0, 2.30.0 and 3.49.0 (spot checks, not every
release). 1.0.0 cannot be used (its `create` has no `tools` argument). The test suite (379 tests, 98% line coverage) runs in CI (GitHub Actions) on Python 3.9, 3.10, 3.12 and 3.13 with openai 1.30.5, 1.82.0, 1.109.1, 2.30.0 and the newest release, on every push and every Monday. A separate CI job builds the wheel and tests the installed wheel in a clean environment.
