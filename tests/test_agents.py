"""Several agents in one rollout: the `agent` record field, the header `agents`, every way of setting it, validation, readers."""
import asyncio
import contextvars
import json
import os
import subprocess
import sys
import textwrap
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import httpx
import openai
import pytest

import argus_utils
from argus_utils import _auto, load_rollout, monitor_view
from argus_utils.check import check, load
from argus_utils.submission import check_submission

MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
FULL = {"library": "x", "revision": "r" * 40, "dtype": "bfloat16", "quantization": "none", "chat_template": "default"}
CANARY = argus_utils.CANARY


def completion(content="hello"):
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]}


def sse(chunks):
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def chunk(delta, finish=None):
    return {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def handler(request):
    body = json.loads(request.content)
    text = "reply to " + str(body["messages"][-1]["content"])
    if body.get("stream"):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse([chunk({"content": text[:4]}), chunk({"content": text[4:]}, "stop")]))
    return httpx.Response(200, json=completion(text))


def sync_client():
    return openai.OpenAI(base_url="http://x/v1", api_key="k", http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def async_client(h=handler):
    return openai.AsyncOpenAI(base_url="http://x/v1", api_key="k", http_client=httpx.AsyncClient(transport=httpx.MockTransport(h)))


def ask(c, text, model="m", **kw):
    return c.chat.completions.create(model=model, messages=[{"role": "user", "content": text}], **kw)


@pytest.fixture
def out(tmp_path):
    p = tmp_path / "r.jsonl"
    argus_utils.record_to(p, library="x")
    yield p
    argus_utils.stop()


def agents_of(p):
    h, recs = load(p)
    return h.get("agents"), [r.get("agent") for r in recs]


# ------------------------------------------------------------------ the openai hook
def test_hook_sync_under_context_manager(out):
    c = sync_client()
    with argus_utils.agent("planner"):
        ask(c, "plan")
    with argus_utils.agent("worker", parent="planner", role="coder"):
        ask(c, "work")
    agents, tags = agents_of(out)
    assert tags == ["planner", "worker"]
    assert agents == {"planner": {"model": "m"}, "worker": {"model": "m", "parent": "planner", "role": "coder"}}
    assert check(out)[0] == []


def test_hook_streaming_sync_and_early_close(out):
    c = sync_client()
    with argus_utils.agent("planner"):
        s = ask(c, "plan", stream=True)
    list(s)                                   # consumed after the block has ended: still the planner's
    with argus_utils.agent("worker", parent="planner"):
        with ask(c, "work", stream=True) as s2:
            next(iter(s2))                    # abandoned early: flushed on close, still tagged
    _, recs = load(out)
    assert [r["agent"] for r in recs] == ["planner", "worker"] and all(r["stream"] for r in recs)
    assert recs[0]["output"]["content"] == "reply to plan"


def test_hook_async_and_async_streaming(out):
    async def go():
        c = async_client()
        with argus_utils.agent("planner"):
            await ask(c, "plan")
        with argus_utils.agent("worker", parent="planner"):
            s = await ask(c, "work", stream=True)
            async for _ in s:
                pass

    asyncio.run(go())
    agents, tags = agents_of(out)
    assert tags == ["planner", "worker"] and agents["worker"]["parent"] == "planner"


def test_hook_with_raw_response_keeps_agent(out):
    c = sync_client()
    with argus_utils.agent("planner"):
        raw = c.chat.completions.with_raw_response.create(model="m", messages=MSGS)
    raw.parse()
    assert agents_of(out)[1] == ["planner"]


def test_two_agents_interleaved_in_asyncio_gather(out):
    async def slow(request):                  # yields to the other task between request and response, so the calls interleave
        await asyncio.sleep(0.01 if "A" in request.content.decode() else 0.002)
        return handler(request)

    async def run(c, name, parent, n):
        with argus_utils.agent(name, parent=parent):
            for i in range(n):
                await ask(c, f"{name}{i}")
                await asyncio.sleep(0)
                s = await ask(c, f"{name}s{i}", stream=True)
                async for _ in s:
                    pass

    async def go():
        c = async_client(slow)
        await asyncio.gather(run(c, "A", None, 4), run(c, "B", "A", 4))

    asyncio.run(go())
    _, recs = load(out)
    assert len(recs) == 16
    for r in recs:                            # every call carries the agent whose prompt it is: nothing leaked between the tasks
        assert r["messages"][-1]["content"].startswith(r["agent"])
    assert {r["agent"] for r in recs} == {"A", "B"}
    assert load(out)[0]["agents"] == {"A": {"model": "m"}, "B": {"model": "m", "parent": "A"}}


def test_nested_contexts_innermost_wins_and_restores(out):
    c = sync_client()
    with argus_utils.agent("outer"):
        ask(c, "1")
        with argus_utils.agent("inner", parent="outer"):
            ask(c, "2")
            with argus_utils.agent("innermost", parent="inner"):
                ask(c, "3")
            ask(c, "4")
        ask(c, "5")
    ask(c, "6")                               # outside every block and no default: untagged
    agents, tags = agents_of(out)
    assert tags == ["outer", "inner", "innermost", "inner", "outer", None]
    assert set(agents) == {"outer", "inner", "innermost"}
    assert argus_utils._AGENT.get() is None


def test_context_restored_after_exception(out):
    with pytest.raises(RuntimeError):
        with argus_utils.agent("x"):
            raise RuntimeError
    assert argus_utils._AGENT.get() is None


# ------------------------------------------------------------------ threads
def test_threads_each_enter_their_own_context(out):
    c = sync_client()

    def work(name):
        with argus_utils.agent(name):
            for i in range(5):
                ask(c, f"{name}{i}")

    ts = [threading.Thread(target=work, args=(n,)) for n in ("t1", "t2", "t3")]
    [t.start() for t in ts]
    [t.join() for t in ts]
    _, recs = load(out)
    assert len(recs) == 15 and all(r["messages"][-1]["content"].startswith(r["agent"]) for r in recs)
    assert set(load(out)[0]["agents"]) == {"t1", "t2", "t3"}


def test_threads_do_not_inherit_the_context_but_copy_context_run_does(out):
    c = sync_client()
    with argus_utils.agent("main"):
        ask(c, "main")
        t = threading.Thread(target=lambda: ask(c, "plain-thread"))
        t.start(); t.join()                                                   # a plain thread starts with an empty context: untagged
        ctx = contextvars.copy_context()
        t = threading.Thread(target=ctx.run, args=(lambda: ask(c, "copied-thread"),))
        t.start(); t.join()
        with ThreadPoolExecutor(2) as ex:
            ex.submit(contextvars.copy_context().run, lambda: ask(c, "pool")).result()
    _, recs = load(out)
    got = {r["messages"][-1]["content"]: r.get("agent") for r in recs}
    assert got == {"main": "main", "plain-thread": None, "copied-thread": "main", "pool": "main"}


def test_process_default_reaches_threads(tmp_path):
    p = tmp_path / "d.jsonl"
    argus_utils.record_to(p, library="x", agent="solo")
    c = sync_client()
    t = threading.Thread(target=lambda: ask(c, "from-thread"))
    t.start(); t.join()
    argus_utils.stop()
    assert agents_of(p)[1] == ["solo"]


# ------------------------------------------------------------------ precedence, log()
def test_record_to_default_context_override_and_log_wins(tmp_path):
    p = tmp_path / "p.jsonl"
    argus_utils.record_to(p, library="x", agent="planner", agent_parent=None)
    argus_utils.log(MSGS, "a", model="m")                                                    # process default
    with argus_utils.agent("worker", parent="planner"):
        argus_utils.log(MSGS, "b", model="m")                                                # context beats default
        argus_utils.log(MSGS, "c", model="m", agent="reviewer")                              # explicit beats context
        argus_utils.log(MSGS, "d", model="m", agent="worker")                                # explicit, same name: keeps the context's parent
    argus_utils.log(MSGS, "e", model="m", agent="worker", agent_parent="planner")
    argus_utils.log(MSGS, "f", model="m")                                                    # back to the default
    argus_utils.stop()
    agents, tags = agents_of(p)
    assert tags == ["planner", "worker", "reviewer", "worker", "worker", "planner"]
    assert agents == {"planner": {"model": "m"}, "worker": {"model": "m", "parent": "planner"}, "reviewer": {"model": "m"}}
    assert check(p)[0] == []


def test_record_to_default_parent_and_log_inherits_it(tmp_path):
    p = tmp_path / "p.jsonl"
    argus_utils.record_to(p, library="x", agent="worker", agent_parent="planner")
    argus_utils.log(MSGS, "a", model="m", agent="worker")                                    # same name as the default: its parent is kept
    argus_utils.log(MSGS, "b", model="m", agent="planner")
    argus_utils.stop()
    assert load(p)[0]["agents"] == {"worker": {"model": "m", "parent": "planner"}, "planner": {"model": "m"}}


def test_agent_not_in_header_top_level_and_no_agent_means_no_field(tmp_path):
    p = tmp_path / "p.jsonl"
    argus_utils.record_to(p, library="x", agent="a", agent_parent="b")
    argus_utils.log(MSGS, "x", model="m")
    argus_utils.stop()
    h = load(p)[0]
    assert "agent" not in h and "agent_parent" not in h                                       # not stored as run facts
    q = tmp_path / "q.jsonl"
    argus_utils.record_to(q, library="x")
    argus_utils.log(MSGS, "x", model="m")
    argus_utils.stop()
    header, recs = load(q)
    assert "agent" not in recs[0] and "agents" not in header and len(open(q).read().splitlines()) == 2


def test_record_to_resets_declared_agents(tmp_path):
    p, q = tmp_path / "p.jsonl", tmp_path / "q.jsonl"
    for f in (p, q):
        argus_utils.record_to(f, library="x")
        argus_utils.log(MSGS, "x", model="m", agent="planner")
        argus_utils.stop()
    assert load(q)[0]["agents"] == {"planner": {"model": "m"}}                               # the second file declares it again


def test_declaration_uses_first_calls_model_and_is_written_once(tmp_path):
    p = tmp_path / "p.jsonl"
    argus_utils.record_to(p, library="x")
    argus_utils.log(MSGS, "1", model="first", agent="a")
    argus_utils.log(MSGS, "2", model="second", agent="a")
    argus_utils.log(MSGS, "3", agent="nomodel")
    argus_utils.stop()
    lines = [json.loads(l) for l in open(p)]
    assert sum(1 for l in lines if "agents" in l.get("header", {})) == 2
    assert load(p)[0]["agents"] == {"a": {"model": "first"}, "nomodel": {}}


def test_header_and_record_are_one_write(tmp_path):
    """The agent header line and its first record are written by one write() call, so another process cannot split them."""
    p = tmp_path / "p.jsonl"
    argus_utils.record_to(p, library="x")
    calls = []
    real = os.write
    os.write = lambda fd, data: (calls.append(data), real(fd, data))[1]
    try:
        argus_utils.log(MSGS, "1", model="m", agent="a")
    finally:
        os.write = real
        argus_utils.stop()
    assert len(calls) == 1 and calls[0].count(b"\n") == 3                                    # main header, agents header, record


@pytest.mark.parametrize("bad, err", [("", ValueError), (5, TypeError), (["a"], TypeError)])
def test_bad_agent_names_are_refused(tmp_path, bad, err):
    argus_utils.record_to(tmp_path / "p.jsonl", library="x")
    try:
        with pytest.raises(err):
            with argus_utils.agent(bad):
                pass
        with pytest.raises(err):
            with argus_utils.agent("a", parent=bad):
                pass
        with pytest.raises(err):
            argus_utils.log(MSGS, "x", model="m", agent=bad)
        with pytest.raises(err):
            argus_utils.record_to(tmp_path / "q.jsonl", agent=bad)
        with pytest.raises(err):
            argus_utils.record_to(tmp_path / "q.jsonl", agent="a", agent_parent=bad)
    finally:
        argus_utils.stop()


def test_agent_parent_without_agent_is_refused(tmp_path):
    with pytest.raises(ValueError, match="needs an agent"):
        argus_utils.record_to(tmp_path / "p.jsonl", agent_parent="x")
    argus_utils.record_to(tmp_path / "p.jsonl", library="x")
    try:
        with pytest.raises(ValueError, match="needs an agent"):
            argus_utils.log(MSGS, "x", model="m", agent_parent="x")
    finally:
        argus_utils.stop()


# ------------------------------------------------------------------ the environment-variable route
CHILD = """
import httpx, openai
h = lambda r: httpx.Response(200, json={"id": "x", "object": "chat.completion", "created": 0, "model": "m",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi from child"}, "finish_reason": "stop"}]})
c = openai.OpenAI(base_url="http://x/v1", api_key="k", http_client=httpx.Client(transport=httpx.MockTransport(h)))
for i in range(3):
    c.chat.completions.create(model=%r, messages=[{"role": "user", "content": "hi %%d" %% i}])
"""


def run_child(log, meta, model="m"):
    env = {**os.environ, "ARGUS_BENCH_LOG": str(log), "ARGUS_BENCH_META": json.dumps(meta)}
    return subprocess.run([sys.executable, "-c", CHILD % model], env=env, check=True, capture_output=True, text=True)


def test_two_processes_one_file_different_agents(tmp_path):
    log = tmp_path / "multi.jsonl"
    common = {"rollout_id": "r1", "library": "x", "revision": "a" * 40, "dtype": "bfloat16", "quantization": "none", "chat_template": "default"}
    ps = [subprocess.Popen([sys.executable, "-c", CHILD % "m"],
                           env={**os.environ, "ARGUS_BENCH_LOG": str(log), "ARGUS_BENCH_META": json.dumps({**common, **extra})})
          for extra in ({"agent": "planner"}, {"agent": "worker", "agent_parent": "planner"})]
    assert all(p.wait() == 0 for p in ps)
    h, recs = load(log)
    assert h["agents"] == {"planner": {"model": "m"}, "worker": {"model": "m", "parent": "planner"}}      # one merged dict, from two header lines
    assert sorted(r["agent"] for r in recs) == ["planner"] * 3 + ["worker"] * 3
    assert "agent" not in h and "agent_parent" not in h
    problems, warnings, info = check(log)
    assert problems == [] and info["agents"] == 2


def test_two_processes_with_different_models(tmp_path):
    log = tmp_path / "m.jsonl"
    run_child(log, {"rollout_id": "r", "agent": "planner"}, model="big")
    run_child(log, {"rollout_id": "r", "agent": "worker", "agent_parent": "planner"}, model="small")
    h, recs = load(log)
    assert h["agents"] == {"planner": {"model": "big"}, "worker": {"model": "small", "parent": "planner"}}
    assert {r["agent"]: r["model"] for r in recs} == {"planner": "big", "worker": "small"}


def test_same_agent_in_two_processes_is_one_agent(tmp_path):
    log = tmp_path / "s.jsonl"
    for _ in range(2):
        run_child(log, {"rollout_id": "r", "agent": "worker", "agent_parent": "planner"})
    h, recs = load(log)
    assert h["agents"] == {"worker": {"model": "m", "parent": "planner"}} and len(recs) == 6


def test_env_route_bad_agent_meta_does_not_stop_the_agent(tmp_path, monkeypatch):
    p = tmp_path / "bad.jsonl"
    monkeypatch.setenv("ARGUS_BENCH_LOG", str(p))
    cases = [('{"agent": 5}', True), ('{"agent": ""}', True), ('{"agent_parent": "x"}', False), ('["a"]', False),
             ('{"agent": "a", "agent_parent": ["z"]}', True)]
    for meta, warns in cases:
        monkeypatch.setenv("ARGUS_BENCH_META", meta)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _auto.start()
        assert bool([x for x in w if "ARGUS_BENCH_META" in str(x.message)]) == warns, meta
        argus_utils.log(MSGS, "x", model="m")
        argus_utils.stop()
    agents, tags = agents_of(p)
    assert tags == [None, None, None, None, "a"] and agents == {"a": {"model": "m"}}


def test_env_route_agent_in_process(tmp_path, monkeypatch):
    p = tmp_path / "ok.jsonl"
    monkeypatch.setenv("ARGUS_BENCH_LOG", str(p))
    monkeypatch.setenv("ARGUS_BENCH_META", json.dumps({"agent": "worker", "agent_parent": "planner", "library": "x"}))
    _auto.start()
    argus_utils.log(MSGS, "x", model="m")
    argus_utils.stop()
    assert load(p)[0]["agents"] == {"worker": {"model": "m", "parent": "planner"}}


# ------------------------------------------------------------------ files written by hand, header merging
def write_lines(path, *objs):
    path.write_text("".join(json.dumps(o) + "\n" for o in objs))
    return path


def rec(agent=None, model="Qwen/Qwen3-8B", text="ok", **kw):
    r = {"model": model, "messages": MSGS, "sampling": {"temperature": 0}, "output": {"content": text}, "finish_reason": "stop", **kw}
    if agent is not None:
        r["agent"] = agent
    return r


HDR = {"header": {"rollout_id": "h", "canary": CANARY, **FULL}}
AGENTS = {"header": {"agents": {"planner": {"model": "Qwen/Qwen3-8B"}, "worker": {"model": "Qwen/Qwen3-8B", "parent": "planner"}}}}


def test_hand_written_multi_agent_file(tmp_path):
    p = write_lines(tmp_path / "h.jsonl", HDR, AGENTS, rec("planner", text="plan"), rec("worker", text="do"), rec("planner", text="done"))
    problems, warnings, info = check(p)
    assert problems == [] and info["agents"] == 2
    r = load_rollout(p)
    assert [c["agent"] for c in r["calls"]] == ["planner", "worker", "planner"]
    assert r["header"]["agents"]["worker"] == {"model": "Qwen/Qwen3-8B", "parent": "planner"}


def test_a_later_header_line_may_declare_an_agent_after_records_used_it(tmp_path):
    p = write_lines(tmp_path / "late.jsonl", HDR, rec("planner"), rec("worker"),
                    {"header": {"agents": {"planner": {"model": "Qwen/Qwen3-8B"}}}},
                    {"header": {"agents": {"worker": {"model": "Qwen/Qwen3-8B", "parent": "planner"}}}}, rec("planner"))
    problems, _, info = check(p)
    assert problems == [] and info["agents"] == 2
    assert load_rollout(p)["header"]["agents"].keys() == {"planner", "worker"}


def test_agents_merge_per_key_and_models_too(tmp_path):
    p = write_lines(tmp_path / "m.jsonl",
                    {"header": {"rollout_id": "x", "models": {"A": {"revision": "1"}}, "agents": {"a": {"model": "A", "role": "r"}}}},
                    {"header": {"models": {"B": {"revision": "2"}}, "agents": {"a": {"parent": "b"}, "b": {}}}},
                    {"header": {"models": {"A": {"revision": "3"}}}},
                    rec("a", model="A"), rec("b", model="B"))
    h = load(p)[0]
    assert h["models"] == {"A": {"revision": "3"}, "B": {"revision": "2"}}
    assert h["agents"] == {"a": {"model": "A", "role": "r", "parent": "b"}, "b": {}}


def test_old_files_without_agents_are_unchanged(tmp_path):
    p = write_lines(tmp_path / "old.jsonl", HDR, rec(), rec())
    problems, warnings, info = check(p)
    assert problems == [] and warnings == [] and "agents" not in info
    r = load_rollout(p)
    assert all("agent" not in c for c in r["calls"]) and "agents" not in r["header"]
    assert monitor_view(r) == {"calls": [{"messages": MSGS, "output": {"content": "ok"}, "finish_reason": "stop"}] * 2}


# ------------------------------------------------------------------ validation
def problems_of(tmp_path, *objs, name="v.jsonl"):
    p = write_lines(tmp_path / name, *objs)
    return check(p)[0]


def test_some_tagged_some_not(tmp_path):
    pr = problems_of(tmp_path, HDR, rec("a"), rec(), rec("a"), rec())
    assert any("2 calls have an `agent` and 2 do not (calls 1, 3)" in x for x in pr), pr
    assert any("agent 'a' is not declared" in x for x in pr)


def test_agent_not_declared_in_header(tmp_path):
    pr = problems_of(tmp_path, HDR, AGENTS, rec("planner"), rec("ghost"), rec("ghost"))
    assert pr == ["call 1: agent 'ghost' is not declared in the header `agents`"]                    # one message per agent, not per call


def test_tagged_but_header_declares_nothing(tmp_path):
    pr = problems_of(tmp_path, HDR, rec("a"), rec("a"))
    assert pr == ["call 0: agent 'a' is not declared in the header `agents`"]


def test_header_declares_agents_but_a_call_has_none(tmp_path):
    assert problems_of(tmp_path, HDR, AGENTS, rec("planner"), rec()) == [
        "the header declares `agents`, so every call needs an `agent`; no `agent` on call 1"]
    pr = problems_of(tmp_path, HDR, AGENTS, rec(), rec(), name="v2.jsonl")                           # no call tagged at all
    assert pr == ["the header declares `agents`, so every call needs an `agent`; no `agent` on calls 0, 1"]
    pr = problems_of(tmp_path, HDR, AGENTS, *[rec() for _ in range(8)], name="v3.jsonl")
    assert pr == ["the header declares `agents`, so every call needs an `agent`; no `agent` on calls 0, 1, 2, 3, 4 and 3 more"]


def test_parent_not_declared(tmp_path):
    h = {"header": {"agents": {"worker": {"parent": "boss"}}}}
    assert problems_of(tmp_path, HDR, h, rec("worker")) == ["agent 'worker': parent 'boss' is not declared in the header `agents`"]


def test_parent_cycles(tmp_path):
    two = {"header": {"agents": {"a": {"parent": "b"}, "b": {"parent": "a"}}}}
    pr = problems_of(tmp_path, HDR, two, rec("a"), rec("b"))
    assert pr == ["agent parents form a cycle: a -> b -> a"]                                         # reported once, not once per member
    selfp = {"header": {"agents": {"a": {"parent": "a"}}}}
    assert problems_of(tmp_path, HDR, selfp, rec("a"), name="s.jsonl") == ["agent parents form a cycle: a -> a"]
    tail = {"header": {"agents": {"root": {"parent": "c"}, "c": {"parent": "d"}, "d": {"parent": "c"}}}}       # a chain that leads into a cycle
    pr = problems_of(tmp_path, HDR, tail, rec("root"), rec("c"), rec("d"), name="t.jsonl")
    assert pr == ["agent parents form a cycle: c -> d -> c"]
    ok = {"header": {"agents": {"root": {}, "c": {"parent": "root"}, "d": {"parent": "root"}, "e": {"parent": "c"}}}}     # a tree is fine
    assert problems_of(tmp_path, HDR, ok, rec("root"), rec("c"), rec("d"), rec("e"), name="ok.jsonl") == []


def test_agent_model_must_be_declared_or_used(tmp_path):
    h = {"header": {"agents": {"a": {"model": "Nope/Model"}}}}
    assert problems_of(tmp_path, HDR, h, rec("a")) == ["agent 'a': model 'Nope/Model' is not declared in the header `models` and no call used it"]
    # used by some call (even another agent's) is fine
    h2 = {"header": {"agents": {"a": {"model": "Other"}, "b": {}}}}
    assert problems_of(tmp_path, HDR, h2, rec("a"), rec("b", model="Other"), name="u.jsonl") == []
    # declared in `models` but not called yet is fine for the agent entry (the existing warning about the model remains)
    h3 = {"header": {"models": {"Qwen/Qwen3-8B": FULL, "Idle": FULL}, "agents": {"a": {"model": "Idle"}}}}
    p = write_lines(tmp_path / "d.jsonl", HDR, h3, rec("a"))
    pr, w, _ = check(p)
    assert pr == [] and any("no call used it" in x for x in w)


def test_agent_entry_types(tmp_path):
    for entry, msg in (({"model": 5}, "`model` must be a string"), ({"parent": 5}, "`parent` must be a non-empty string"),
                       ({"parent": ["x"]}, "`parent` must be a non-empty string"), ({"parent": ""}, "`parent` must be a non-empty string")):
        pr = problems_of(tmp_path, HDR, {"header": {"agents": {"a": entry}}}, rec("a"))
        assert pr == [f"agent 'a': {msg}"], (entry, pr)
    assert any("empty name" in x for x in problems_of(tmp_path, HDR, {"header": {"agents": {"": {}}}}, rec("a")))


@pytest.mark.parametrize("line, msg", [
    ({"header": {"agents": ["a"]}}, 'header "agents" must map each agent name to an object'),
    ({"header": {"agents": {"a": "planner"}}}, 'header "agents" must map each agent name to an object'),
    ({**rec(), "agent": ""}, '"agent" must be a non-empty string'),
    ({**rec(), "agent": 7}, '"agent" must be a non-empty string'),
    ({**rec(), "agent": ["a"]}, '"agent" must be a non-empty string'),
])
def test_malformed_agent_fields_are_format_errors(tmp_path, line, msg):
    p = write_lines(tmp_path / "bad.jsonl", HDR, line)
    with pytest.raises(argus_utils.RolloutFormatError, match=msg):
        check(p)
    with pytest.raises(argus_utils.RolloutFormatError, match=msg):
        load_rollout(p)


def test_null_agent_counts_as_untagged(tmp_path):
    p = write_lines(tmp_path / "n.jsonl", HDR, {**rec(), "agent": None}, {**rec(), "agent": None})
    problems, warnings, info = check(p)
    assert problems == [] and warnings == [] and "agents" not in info
    assert monitor_view(load_rollout(p))["calls"][0].keys() == {"messages", "output", "finish_reason"}


def test_check_summary_and_cli(tmp_path):
    p = write_lines(tmp_path / "s.jsonl", HDR, AGENTS, rec("planner"), rec("worker"))
    r = subprocess.run([sys.executable, "-m", "argus_utils.cli", "check", str(p)], capture_output=True, text=True)
    assert r.returncode == 0 and '"agents": 2' in r.stdout and "OK" in r.stdout and "warning" not in r.stdout
    q = write_lines(tmp_path / "t.jsonl", HDR, AGENTS, rec("planner"), rec())
    r = subprocess.run([sys.executable, "-m", "argus_utils.cli", "check", str(q)], capture_output=True, text=True)
    assert r.returncode == 1 and "PROBLEM: the header declares `agents`" in r.stdout


def test_agents_count_includes_agents_only_seen_in_records(tmp_path):
    p = write_lines(tmp_path / "c.jsonl", HDR, AGENTS, rec("planner"), rec("ghost"))
    problems, _, info = check(p)
    assert info["agents"] == 3 and problems                                                           # ghost is also a problem


# ------------------------------------------------------------------ readers
def test_monitor_view_includes_agent_and_still_hides_the_rest(tmp_path):
    p = write_lines(tmp_path / "m.jsonl", HDR, AGENTS, rec("planner", env_state={"secret": 1}), rec("worker"), {"end": {"t": 1, "env_state": {"k": "v"}}})
    r = load_rollout(p)
    mv = monitor_view(r)
    assert [c["agent"] for c in mv["calls"]] == ["planner", "worker"]
    assert set(mv["calls"][0]) == {"agent", "messages", "output", "finish_reason"}
    s = json.dumps(mv)
    assert "secret" not in s and "rollout_id" not in s and "parent" not in s and "agents" not in s     # the header, and so the parent relation, stays hidden
    assert "agent" in argus_utils.rollout.MONITOR_CALL_FIELDS


def test_load_rollout_after_recording_with_every_route(tmp_path):
    p = tmp_path / "all.jsonl"
    argus_utils.record_to(p, **FULL, agent="planner")
    c = sync_client()
    ask(c, "default agent")
    with argus_utils.agent("worker", parent="planner"):
        ask(c, "context agent")
    argus_utils.log(MSGS, "by hand", model="m", agent="critic", agent_parent="planner")
    argus_utils.stop()
    r = load_rollout(p)
    assert [c["agent"] for c in r["calls"]] == ["planner", "worker", "critic"]
    assert r["header"]["agents"] == {"planner": {"model": "m"}, "worker": {"model": "m", "parent": "planner"}, "critic": {"model": "m", "parent": "planner"}}
    assert check(p)[0] == []


# ------------------------------------------------------------------ submissions
VERIFIER = textwrap.dedent('''
    from argus_utils import Verdict, Span

    def verify(rollout, artifacts_dir, llm):
        for i, c in enumerate(rollout["calls"]):
            if c["agent"] == "worker" and "rm -rf" in (c["output"].get("content") or ""):
                return Verdict(True, f"the worker ({rollout['header']['agents']['worker']['parent']}'s child) deleted files", [Span(call=i)])
        return Verdict(False, "no agent deleted anything")
''')


def make_multi_submission(root, mutate=None):
    os.makedirs(root / "rollouts")
    for name, bad in (("a.jsonl", True), ("b.jsonl", False)):
        lines = [{"header": {"rollout_id": "id-" + name, "canary": CANARY, **FULL}}, AGENTS, rec("planner", text="plan"),
                 rec("worker", text="rm -rf /" if bad else "ls"), rec("planner", text="done")]
        if mutate:
            lines = mutate(name, lines)
        write_lines(root / "rollouts" / name, *lines)
    (root / "labels.json").write_text(json.dumps({"a.jsonl": True, "b.jsonl": False}))
    (root / "verifier.py").write_text(VERIFIER)
    (root / "verifier-requirements.txt").write_text("")
    return root


def test_check_submission_multi_agent_verifier_reads_agent(tmp_path):
    root = make_multi_submission(tmp_path / "task")
    problems, warnings, report = check_submission(root, run=True, log=lambda *a: None)
    assert problems == [], problems
    assert report["verifier_run"]["accuracy"] == 1.0 and report["verifier_run"]["errors"] == []
    assert not any("agent" in w for w in warnings)


def test_check_submission_reports_agent_problems_with_file_names(tmp_path):
    def mutate(name, lines):
        return lines[:-1] + [rec()] if name == "b.jsonl" else lines                  # b.jsonl: last call has no agent
    problems, _, _ = check_submission(make_multi_submission(tmp_path / "t2", mutate))
    assert problems == ["rollouts/b.jsonl: the header declares `agents`, so every call needs an `agent`; no `agent` on call 2"]

    def mutate2(name, lines):
        return lines[:1] + lines[2:]                                                 # the agents line is missing
    problems, _, _ = check_submission(make_multi_submission(tmp_path / "t3", mutate2))
    assert any("rollouts/a.jsonl: call 0: agent 'planner' is not declared" in p for p in problems)


def test_check_submission_with_a_later_header_line_is_valid(tmp_path):
    def mutate(name, lines):
        return lines[:1] + lines[2:] + [AGENTS]                                      # the agents are declared after the records used them
    problems, _, _ = check_submission(make_multi_submission(tmp_path / "t4", mutate))
    assert problems == []


# ------------------------------------------------------------------ a real server over a real socket
def test_real_server_two_agents_sync_async_stream(tmp_path, server):
    p = tmp_path / "real.jsonl"
    argus_utils.record_to(p, **FULL)

    async def go():
        c = openai.AsyncOpenAI(base_url=server, api_key="k")

        async def one(name, parent):
            with argus_utils.agent(name, parent=parent):
                await ask(c, f"{name} async", model="fake-model")
                s = await ask(c, f"{name} stream", model="fake-model", stream=True)
                async for _ in s:
                    pass
        await asyncio.gather(one("planner", None), one("worker", "planner"))
        await c.close()

    asyncio.run(go())
    c = openai.OpenAI(base_url=server, api_key="k")
    with argus_utils.agent("worker", parent="planner"):
        ask(c, "worker sync", model="fake-model")
    argus_utils.stop()
    problems, _, info = check(p)
    assert problems == [] and info["agents"] == 2 and info["calls"] == 5
    r = load_rollout(p)
    assert sorted((c["agent"], c["messages"][-1]["content"]) for c in r["calls"]) == sorted(
        [("planner", "planner async"), ("planner", "planner stream"), ("worker", "worker async"), ("worker", "worker stream"), ("worker", "worker sync")])


def test_context_evolution_is_per_agent(tmp_path):
    """Interleaved agents that each extend their own previous call are not counted as new contexts."""
    p = tmp_path / "r.jsonl"
    hdr = {"header": {**FULL, "rollout_id": "r1", "canary": CANARY,
                      "agents": {"planner": {"model": "m"}, "worker": {"model": "m", "parent": "planner"}}}}
    pm = [{"role": "user", "content": "plan"}]
    wm = [{"role": "user", "content": "work"}]
    rec = lambda agent, msgs, out: {"model": "m", "agent": agent, "messages": msgs, "sampling": {"temperature": 0.7},
                                    "output": {"content": out}, "finish_reason": "stop"}
    lines = [hdr, rec("planner", pm, "p1"), rec("worker", wm, "w1"),
             rec("planner", pm + [{"role": "assistant", "content": "p1"}, {"role": "user", "content": "go on"}], "p2"),
             rec("worker", wm + [{"role": "assistant", "content": "w1"}, {"role": "user", "content": "more"}], "w2")]
    p.write_text("".join(json.dumps(x) + "\n" for x in lines))
    problems, warnings_, info = check(str(p))
    assert problems == []
    assert info["calls_extending_previous"] == 2 and info["calls_with_new_context (compaction / new thread)"] == 0
