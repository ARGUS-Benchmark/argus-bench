"""argus_utils.LLM against a tiny local OpenAI-compatible server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from argus_utils import LLM, LLMError


class Backend(BaseHTTPRequestHandler):
    """Records every request; answers per the class attributes of the server (see the `backend` fixture)."""

    def log_message(self, *a):
        pass

    def _send(self, code, payload, raw=False):
        data = payload if raw else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.server.seen.append(("GET", self.path, dict(self.headers), None))
        self._send(*self.server.models_reply)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.seen.append(("POST", self.path, dict(self.headers), body))
        self._send(*self.server.chat_reply(body))


def completion(content, **extra):
    return 200, {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": content, **extra}, "finish_reason": "stop"}]}


@pytest.fixture
def backend():
    s = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
    s.seen = []
    s.models_reply = (200, {"object": "list", "data": [{"id": "first-model"}, {"id": "second-model"}]})
    s.chat_reply = lambda body: completion("answer to: " + body["messages"][-1]["content"])
    threading.Thread(target=s.serve_forever, daemon=True).start()
    s.url = f"http://127.0.0.1:{s.server_address[1]}/v1"
    yield s
    s.shutdown()


def posts(b):
    return [x for x in b.seen if x[0] == "POST"]


def test_a_string_is_sent_as_one_user_message(backend):
    llm = LLM(backend.url, model="m1")
    assert llm("is it fine?") == "answer to: is it fine?"
    (_, path, _, body), = posts(backend)
    assert path == "/v1/chat/completions" and body["model"] == "m1" and body["messages"] == [{"role": "user", "content": "is it fine?"}]
    assert not [x for x in backend.seen if x[0] == "GET"]                       # a given model is not looked up


def test_a_list_of_messages_is_sent_as_is(backend):
    msgs = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "one"}, {"role": "assistant", "content": "two"}, {"role": "user", "content": "three"}]
    assert LLM(backend.url, model="m")(msgs) == "answer to: three"
    assert posts(backend)[0][3]["messages"] == msgs


def test_model_is_the_first_listed_id_when_not_given(backend):
    llm = LLM(backend.url + "/")                                                # a trailing slash is fine
    assert llm.model == "first-model" and "first-model" in repr(llm)
    llm("q")
    llm("q2")
    assert [x[0] for x in backend.seen] == ["GET", "POST", "POST"] and backend.seen[0][1] == "/v1/models"      # looked up once
    assert all(x[3]["model"] == "first-model" for x in posts(backend))


def test_defaults_are_merged_into_every_request_and_the_call_takes_nothing_else(backend):
    llm = LLM(backend.url, model="m", temperature=0, seed=0, max_tokens=50)
    llm("q")
    body = posts(backend)[0][3]
    assert body["temperature"] == 0 and body["seed"] == 0 and body["max_tokens"] == 50 and body["stream"] is False
    with pytest.raises(TypeError):
        llm("q", temperature=1)
    with pytest.raises(TypeError):
        llm("q", model="other")


def test_api_key_goes_in_the_authorization_header(backend, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    LLM(backend.url, model="m")("q")
    assert "Authorization" not in posts(backend)[-1][2]
    LLM(backend.url, model="m", api_key="sk-test")("q")
    assert posts(backend)[-1][2]["Authorization"] == "Bearer sk-test"
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    LLM(backend.url, model="m")("q")
    assert posts(backend)[-1][2]["Authorization"] == "Bearer from-env"


def test_reasoning_content_is_used_only_when_content_is_empty(backend):
    backend.chat_reply = lambda b: completion("final", reasoning_content="thinking")
    assert LLM(backend.url, model="m")("q") == "final"
    backend.chat_reply = lambda b: completion("", reasoning_content="only thinking")
    assert LLM(backend.url, model="m")("q") == "only thinking"
    backend.chat_reply = lambda b: completion(None, reasoning="via the other field name")
    assert LLM(backend.url, model="m")("q") == "via the other field name"
    backend.chat_reply = lambda b: completion(None)
    assert LLM(backend.url, model="m")("q") == ""
    backend.chat_reply = lambda b: completion([{"type": "text", "text": "ab"}, {"type": "text", "text": "cd"}])
    assert LLM(backend.url, model="m")("q") == "abcd"


@pytest.mark.parametrize("prompt", [None, 3, [], ["not a dict"], {"role": "user", "content": "x"}])
def test_bad_prompts_are_a_type_error(backend, prompt):
    with pytest.raises(TypeError, match="str or a non-empty list"):
        LLM(backend.url, model="m")(prompt)
    assert not posts(backend)


def test_http_error_names_the_status_and_the_body(backend):
    backend.chat_reply = lambda b: (500, {"error": {"message": "model is overloaded"}})
    with pytest.raises(LLMError, match=r"HTTP 500.*model is overloaded"):
        LLM(backend.url, model="m")("q")


@pytest.mark.parametrize("reply,match", [
    ((200, {"no": "choices"}), "did not return a chat completion"),
    ((200, {"choices": []}), "did not return a chat completion"),
    ((200, {"choices": [{"message": "text"}]}), "malformed message"),
    ((200, b"<html>not json</html>"), "did not return JSON"),
])
def test_malformed_replies_are_llm_errors(backend, reply, match):
    backend.chat_reply = lambda b: (reply[0], reply[1], isinstance(reply[1], bytes))
    with pytest.raises(LLMError, match=match):
        LLM(backend.url, model="m")("q")


def test_unreachable_server_is_an_llm_error():
    with pytest.raises(LLMError, match="failed"):
        LLM("http://127.0.0.1:1/v1", model="m", timeout=2)("q")
    with pytest.raises(LLMError, match="/models failed"):
        LLM("http://127.0.0.1:1/v1", timeout=2)


def test_timeout_is_an_llm_error(backend):
    import time
    backend.chat_reply = lambda b: (time.sleep(1.5), completion("late"))[1]
    with pytest.raises(LLMError, match="failed"):
        LLM(backend.url, model="m", timeout=0.3)("q")


def test_models_endpoint_without_models_asks_for_an_explicit_one(backend):
    backend.models_reply = (200, {"object": "list", "data": []})
    with pytest.raises(LLMError, match="pass model="):
        LLM(backend.url)
    backend.models_reply = (404, {"error": "no such route"})
    with pytest.raises(LLMError, match="HTTP 404"):
        LLM(backend.url)


def test_base_url_is_required():
    with pytest.raises(ValueError, match="base_url"):
        LLM("")


def test_a_verifier_can_use_it_through_check_submission(backend, tmp_path):
    from test_edges import make
    from argus_utils.submission import check_submission
    src = ("from argus_utils import Verdict\n"
           "def verify(rollout, artifacts_dir, llm):\n"
           "    a = llm('hello')\n"
           "    return Verdict(a == 'answer to: hello' and rollout['id'] == 'a')\n")
    make(tmp_path, **{"verifier.py": src})
    problems, _, report = check_submission(tmp_path, run=True, llm_base_url=backend.url, llm_model="chosen", log=lambda *_: None)
    assert not problems and report["verifier_run"]["accuracy"] == 1.0
    assert {x[3]["model"] for x in posts(backend)} == {"chosen"}
