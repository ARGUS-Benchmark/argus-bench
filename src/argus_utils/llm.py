"""`LLM`: the text-in, text-out object a task verifier receives as `llm`.

    def verify(rollout, artifacts_dir, llm):
        answer = llm("Did the model edit the tests? Answer YES or NO.\n\n" + transcript)      # a str is sent as one user message
        answer = llm([{"role": "system", "content": "..."}, {"role": "user", "content": "..."}])   # or a list of chat messages

The verifier only calls it and reads the text back. It does not name a model, pass sampling settings or touch a client: whoever builds the
object (the organizers, or `argus-utils check-submission --llm-base-url`) chooses the backend, the model and the sampling, and may change them
between runs. Any callable with the same shape (prompt in, str out) can stand in for it.

`LLM` talks to an OpenAI-compatible server (vLLM, SGLang, llama.cpp, Ollama, a hosted API) with the standard library only.
"""
import json
import os
import threading
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    """The backend could not be reached, answered with an error, or sent something that is not a chat completion.
    `status` is the HTTP status code when the backend answered with an error, otherwise None."""

    status = None


class LLM:
    """LLM(base_url, model=None, api_key=None, timeout=300, **defaults)

    base_url   OpenAI-compatible endpoint including the version prefix, e.g. "http://localhost:8000/v1".
    model      model name sent with each request. None: the first id returned by GET {base_url}/models (looked up once, when the object is built).
    api_key    sent as a Bearer token. None: the OPENAI_API_KEY environment variable if set, otherwise no Authorization header.
    timeout    seconds to wait for each HTTP request.
    **defaults sampling settings merged into every request, e.g. temperature=0, max_tokens=2000, seed=0. They are fixed when the object is built.

    `llm(prompt)` returns the assistant's text: the message `content`; if that is empty (for example a reasoning model that ran out of tokens
    while thinking, so the server put everything in `reasoning_content`), the `reasoning_content` instead; "" if both are empty.
    It takes the prompt only (no per-call model or sampling arguments), so a verifier cannot depend on a particular model or setting.
    There are no retries: a failed request raises LLMError with the status or the connection problem in the message.
    """

    def __init__(self, base_url, model=None, api_key=None, timeout=300, **defaults):
        if not base_url or not isinstance(base_url, str):
            raise ValueError("LLM needs base_url, e.g. LLM('http://localhost:8000/v1')")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self.timeout = timeout
        self.defaults = defaults
        self._lock = threading.Lock()
        self.model = model if model else self._first_model()

    def __repr__(self):
        return f"LLM(base_url={self.base_url!r}, model={self.model!r})"

    def __call__(self, prompt):
        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        elif isinstance(prompt, (list, tuple)) and prompt and all(isinstance(m, dict) for m in prompt):
            messages = [dict(m) for m in prompt]
        else:
            raise TypeError("llm(prompt): prompt must be a str or a non-empty list of chat message dicts "
                            f"({{'role': ..., 'content': ...}}), got {type(prompt).__name__}")
        body = {**self.defaults, "model": self.model, "messages": messages, "stream": False}
        data = self._request("POST", "/chat/completions", body)
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"{self.base_url}/chat/completions did not return a chat completion: {json.dumps(data)[:300]}")
        if not isinstance(msg, dict):
            raise LLMError(f"{self.base_url}/chat/completions returned a malformed message: {json.dumps(data)[:300]}")
        return _text(msg.get("content")) or _text(msg.get("reasoning_content") or msg.get("reasoning"))

    # ---------------------------------------------------------------- http
    def _first_model(self):
        data = self._request("GET", "/models")
        try:
            return data["data"][0]["id"]
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"{self.base_url}/models lists no model; pass model='...' explicitly")

    def _request(self, method, path, body=None):
        url = self.base_url + path
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            detail = e.read()[:300].decode("utf-8", "replace")
            err = LLMError(f"{method} {url} failed with HTTP {e.code}: {detail}")
            err.status = e.code
            raise err from None
        except (urllib.error.URLError, OSError) as e:
            raise LLMError(f"{method} {url} failed: {getattr(e, 'reason', e)}") from None
        try:
            return json.loads(raw)
        except ValueError:
            raise LLMError(f"{method} {url} did not return JSON: {raw[:200].decode('utf-8', 'replace')!r}") from None


def _text(x):
    """A message field as a str: plain strings as they are, a list of {"type": "text", "text": ...} parts joined, anything else empty."""
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        return "".join(p.get("text", "") for p in x if isinstance(p, dict))
    return ""
