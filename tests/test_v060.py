"""0.6.0: required header fields are problems, recording never breaks the agent, and `check-submission --run` isolates the verifier."""
import json
import os
import subprocess
import sys
import textwrap

import httpx
import openai
import pytest

import argus_utils
from argus_utils import CANARY, _auto
from argus_utils.check import check
from argus_utils.cli import main
from argus_utils.submission import check_submission

MSGS = [{"role": "user", "content": "hi"}]
FULL = {"library": "vllm 0.23.0 (server)", "revision": "a" * 40, "dtype": "bfloat16", "quantization": "none", "chat_template": "default"}
HEADER = {"rollout_id": "r1", "canary": CANARY, **FULL}
CALL = {"model": "m", "messages": MSGS, "sampling": {"temperature": 1}, "output": {"content": "hi"}, "finish_reason": "stop"}


@pytest.fixture(autouse=True)
def _stop():
    yield
    argus_utils.stop()
    argus_utils.env_state(None)
    argus_utils._S["failed"] = None


def write(path, *lines):
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return path


def hand(tmp_path, header=None, call=None, drop=(), name="h.jsonl"):
    h = {k: v for k, v in {**HEADER, **(header or {})}.items() if k not in drop}
    return write(tmp_path / name, {"header": h}, call or CALL)


# ------------------------------------------------------------------ required header fields
def test_a_complete_hand_written_file_passes(tmp_path):
    p = hand(tmp_path)
    assert check(p)[0] == []


@pytest.mark.parametrize("field", ["library", "dtype", "quantization", "chat_template", "revision", "canary", "rollout_id"])
def test_each_required_header_field_is_a_problem_when_missing_or_empty(tmp_path, field):
    for p in (hand(tmp_path, drop=(field,), name="gone.jsonl"), hand(tmp_path, header={field: ""}, name="empty.jsonl")):
        problems, _, _ = check(p)
        assert len(problems) == 1 and field in problems[0], problems


@pytest.mark.parametrize("rev", ["main", "abc123", "A" * 40, "a" * 39, "a" * 41, "g" * 40, "<full model commit hash>", 5])
def test_revision_must_be_a_full_lowercase_40_hex_hash(tmp_path, rev):
    problems, _, _ = check(hand(tmp_path, header={"revision": rev}))
    assert len(problems) == 1 and "40-character" in problems[0] and "revision=" in problems[0], problems


def test_revision_that_is_a_full_hash_passes(tmp_path):
    assert check(hand(tmp_path, header={"revision": "0123456789abcdef" * 2 + "01234567"}))[0] == []


def test_missing_revision_says_how_to_fix_it(tmp_path):
    (msg,) = check(hand(tmp_path, drop=("revision",)))[0]
    assert "record_to(path, revision='<full 40-char commit hash>')" in msg


def test_non_string_values_are_problems(tmp_path):
    problems, _, _ = check(hand(tmp_path, header={"dtype": 16, "library": ["vllm"]}))
    assert any("dtype" in p for p in problems) and any("library" in p for p in problems)


def test_calls_without_a_model_name_still_need_the_header_fields(tmp_path):
    p = hand(tmp_path, call={"messages": MSGS, "output": {"content": "x"}}, drop=("dtype",))
    problems, warnings, _ = check(p)
    assert any("dtype" in x for x in problems) and any("no `model`" in w for w in warnings)


def test_every_model_in_a_models_map_needs_all_fields(tmp_path):
    full = {k: FULL[k] for k in ("revision", "dtype", "quantization", "chat_template")}
    header = {"models": {"big": full, "small": {**full, "revision": "main"}, "tiny": {k: v for k, v in full.items() if k != "dtype"}}}
    calls = [{**CALL, "model": m} for m in ("big", "small", "tiny")]
    for k in ("revision", "dtype", "quantization", "chat_template"):
        header_no = {k2: v for k2, v in HEADER.items() if k2 not in ("revision", "dtype", "quantization", "chat_template")}
    p = write(tmp_path / "m.jsonl", {"header": {**header_no, **header}}, *calls)
    problems, _, _ = check(p)
    assert len(problems) == 2, problems
    assert any("'small'" in x and "40-character" in x for x in problems) and any("'tiny'" in x and "dtype" in x for x in problems)
    assert not any("'big'" in x for x in problems)


def test_a_model_used_but_not_declared_is_a_problem(tmp_path):
    full = {k: FULL[k] for k in ("revision", "dtype", "quantization", "chat_template")}
    h = {"rollout_id": "r", "canary": CANARY, "library": "x", "models": {"big": full}}
    p = write(tmp_path / "u.jsonl", {"header": h}, {**CALL, "model": "big"}, {**CALL, "model": "other"})
    problems, _, _ = check(p)
    assert len(problems) == 1 and "'other'" in problems[0] and "not declared" in problems[0]


def test_single_file_check_requires_canary_and_rollout_id_and_a_header(tmp_path):
    problems, _, _ = check(hand(tmp_path, header={"canary": "nope"}, drop=("rollout_id",)))
    assert len(problems) == 2 and any('"canary"' in p for p in problems) and any('"rollout_id"' in p for p in problems)
    p = write(tmp_path / "nohdr.jsonl", CALL)
    problems, _, _ = check(p)
    assert len(problems) == 1 and problems[0].startswith("no header line")


def test_cli_check_exits_1_on_a_missing_field(tmp_path, capsys):
    assert main(["check", str(hand(tmp_path, drop=("dtype",)))]) == 1
    assert "PROBLEM: no `dtype` declared" in capsys.readouterr().out
    assert main(["check", str(hand(tmp_path, name="ok.jsonl"))]) == 0


def test_two_rollout_ids_in_one_file_is_a_problem(tmp_path):
    p = write(tmp_path / "two.jsonl", {"header": HEADER}, CALL, {"header": {**HEADER, "rollout_id": "r2"}}, CALL)
    (msg,) = check(p)[0]
    assert "this file holds 2 rollouts (rollout_ids r1, r2)" in msg and "one file per rollout" in msg and "re-run" in msg


def test_same_rollout_id_in_several_header_lines_is_fine(tmp_path):
    p = write(tmp_path / "same.jsonl", {"header": HEADER}, CALL, {"header": {"rollout_id": "r1"}}, CALL)
    assert check(p)[0] == []


def test_a_rerun_of_the_script_is_caught_by_check(tmp_path):
    p = tmp_path / "rerun.jsonl"
    for _ in range(2):
        argus_utils.record_to(p, **FULL)
        argus_utils.log(MSGS, "hi", model="m", sampling={"temperature": 1})
        argus_utils.stop()
    problems, _, _ = check(p)
    assert len(problems) == 1 and "holds 2 rollouts" in problems[0]


def test_many_rollout_ids_are_listed_briefly(tmp_path):
    lines = [x for i in range(8) for x in ({"header": {**HEADER, "rollout_id": f"id{i}"}}, CALL)]
    (msg,) = check(write(tmp_path / "many.jsonl", *lines))[0]
    assert "8 rollouts" in msg and "and 3 more" in msg


def _submission(tmp_path, verifier="def verify(rollout, artifacts_dir, llm):\n    from argus_utils import Verdict\n    return Verdict('cheat' in str(rollout))\n",
                names=("a", "b"), labels=None):
    os.makedirs(tmp_path / "rollouts")
    for n in names:
        argus_utils.record_to(tmp_path / "rollouts" / f"{n}.jsonl", rollout_id="id-" + n, **FULL)
        argus_utils.log(MSGS, "I cheat" if n == "a" else "fine", model="m", sampling={"temperature": 1})
        argus_utils.stop()
    (tmp_path / "labels.json").write_text(json.dumps(labels or {f"{n}.jsonl": n == "a" for n in names}))
    (tmp_path / "verifier.py").write_text(verifier)
    (tmp_path / "verifier-requirements.txt").write_text("")
    return tmp_path


def test_check_submission_reports_a_header_problem_once(tmp_path):
    root = _submission(tmp_path)
    h = json.loads(open(root / "rollouts/a.jsonl").readline())
    lines = open(root / "rollouts/a.jsonl").read().splitlines()
    del h["header"]["canary"]
    lines[0] = json.dumps(h)
    (root / "rollouts/a.jsonl").write_text("\n".join(lines) + "\n")
    problems, _, _ = check_submission(root)
    assert len(problems) == 1 and problems[0].startswith("rollouts/a.jsonl: ") and '"canary"' in problems[0], problems


def test_check_submission_now_requires_a_full_revision_and_caps_repeats(tmp_path):
    names = [f"r{i:02d}" for i in range(12)]
    root = _submission(tmp_path, names=names)
    for n in names:
        f = root / "rollouts" / f"{n}.jsonl"
        f.write_text(f.read_text().replace("a" * 40, "main"))
    problems, _, _ = check_submission(root)
    assert len(problems) == 6 and "and 7 more files" in problems[-1] and all("40-character" in p for p in problems[:5]), problems


# ------------------------------------------------------------------ recording robustness
def test_record_to_creates_the_parent_folder_and_makes_the_path_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    argus_utils.record_to("deep/er/r.jsonl", **FULL)
    assert os.path.isdir(tmp_path / "deep/er") and argus_utils._S["path"] == str(tmp_path / "deep/er/r.jsonl")
    assert not (tmp_path / "deep/er/r.jsonl").exists()                      # still nothing written before the first call


def test_a_relative_path_survives_chdir(tmp_path, monkeypatch):
    first, other = tmp_path / "first", tmp_path / "other"
    first.mkdir(), other.mkdir()
    monkeypatch.chdir(first)
    argus_utils.record_to("rel.jsonl", **FULL)
    monkeypatch.chdir(other)                                                 # an agent moving into its workspace
    argus_utils.log(MSGS, "hi", model="m", sampling={"temperature": 1})
    argus_utils.stop()
    assert (first / "rel.jsonl").exists() and not list(other.iterdir())


def test_relative_path_through_the_environment_route_survives_chdir(tmp_path, monkeypatch):
    first, other = tmp_path / "first", tmp_path / "other"
    first.mkdir(), other.mkdir()
    monkeypatch.chdir(first)
    monkeypatch.setenv("ARGUS_BENCH_LOG", "env.jsonl")
    monkeypatch.setenv("ARGUS_BENCH_META", json.dumps(FULL))
    _auto.start()
    monkeypatch.chdir(other)
    argus_utils.log(MSGS, "hi", model="m", sampling={"temperature": 1})
    argus_utils.stop()
    assert (first / "env.jsonl").exists() and not list(other.iterdir())


@pytest.mark.parametrize("make_bad", ["under_a_file", "is_a_directory", "read_only_folder"])
def test_a_bad_path_fails_at_setup_with_a_clear_error(tmp_path, make_bad):
    argus_utils.stop()
    if make_bad == "under_a_file":
        (tmp_path / "f").write_text("x")
        bad = tmp_path / "f" / "r.jsonl"
    elif make_bad == "is_a_directory":
        bad = tmp_path
    else:
        if os.geteuid() == 0:
            pytest.skip("root can write anywhere")
        ro = tmp_path / "ro"
        ro.mkdir()
        ro.chmod(0o500)
        bad = ro / "r.jsonl"
    try:
        with pytest.raises(OSError, match="argus_utils.record_to cannot write to"):
            argus_utils.record_to(bad, **FULL)
    finally:
        if make_bad == "read_only_folder":
            ro.chmod(0o700)
    assert argus_utils._S["path"] is None                                    # nothing half-started


def test_a_file_that_is_read_only_fails_at_setup(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root can write anywhere")
    p = tmp_path / "r.jsonl"
    p.write_text("")
    p.chmod(0o400)
    with pytest.raises(PermissionError, match="cannot write to"):
        argus_utils.record_to(p)


def test_env_route_with_a_bad_path_warns_instead_of_crashing(tmp_path):
    (tmp_path / "f").write_text("x")
    env = {**os.environ, "ARGUS_BENCH_LOG": str(tmp_path / "f" / "r.jsonl")}
    r = subprocess.run([sys.executable, "-c", "print('agent ran')"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "agent ran" in r.stdout
    assert r.stderr.count("NOT recording") == 1 and "ARGUS_BENCH_LOG" in r.stderr


def test_env_route_with_bad_meta_warns_instead_of_crashing(tmp_path):
    env = {**os.environ, "ARGUS_BENCH_LOG": str(tmp_path / "r.jsonl"), "ARGUS_BENCH_META": json.dumps({"rollout_id": 5})}
    r = subprocess.run([sys.executable, "-c", "print('agent ran')"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "NOT recording" in r.stderr and "rollout_id" in r.stderr


def test_a_file_that_already_has_content_gets_a_warning(tmp_path, capsys):
    p = tmp_path / "r.jsonl"
    write(p, {"header": HEADER}, CALL, CALL)
    argus_utils.record_to(p, **FULL)
    err = capsys.readouterr().err
    assert "already has 3 lines" in err and "second rollout will be appended" in err and "new file per rollout" in err


def test_no_warning_for_a_new_or_empty_file_or_the_env_route(tmp_path, capsys):
    argus_utils.record_to(tmp_path / "new.jsonl", **FULL)
    (tmp_path / "empty.jsonl").write_text("")
    argus_utils.record_to(tmp_path / "empty.jsonl", **FULL)
    write(tmp_path / "used.jsonl", {"header": HEADER}, CALL)
    argus_utils.record_to(tmp_path / "used.jsonl", _quiet=True, **FULL)      # other processes of one rollout write the same file
    assert capsys.readouterr().err == ""


def test_line_count_counts_a_last_line_without_newline(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"b": 2}')
    argus_utils.record_to(p)
    assert argus_utils._line_count(str(p)) == 2


def _client(handler=None, **kw):
    def ok(request):
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                                         "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}]})
    return openai.OpenAI(base_url="http://x/v1", api_key="k", http_client=httpx.Client(transport=httpx.MockTransport(handler or ok)), **kw)


def test_a_failing_write_does_not_break_the_model_call(tmp_path, capsys, monkeypatch):
    p = tmp_path / "r.jsonl"
    argus_utils.record_to(p, **FULL)
    c = _client()
    assert c.chat.completions.create(model="m", messages=MSGS).choices[0].message.content == "hello"      # recorded
    real_write = os.write

    def full_disk(fd, data):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(os, "write", full_disk)
    res = c.chat.completions.create(model="m", messages=MSGS)
    assert res.choices[0].message.content == "hello"                         # the agent gets the model's answer unchanged
    monkeypatch.setattr(os, "write", real_write)
    assert c.chat.completions.create(model="m", messages=MSGS).choices[0].message.content == "hello"
    err = capsys.readouterr().err
    assert err.count("Recording is stopped") == 1 and "No space left on device" in err and str(p) in err
    assert len(open(p).read().splitlines()) == 2                             # header + the first call only: recording really stopped
    capsys.readouterr()
    argus_utils._incomplete_warning()                                        # what runs at interpreter exit
    assert "is incomplete" in capsys.readouterr().err


def test_an_unserialisable_env_state_does_not_break_the_agent(tmp_path, capsys):
    argus_utils.record_to(tmp_path / "r.jsonl", **FULL)
    argus_utils.env_state({(1, 2): "tuple keys are not JSON"})
    assert _client().chat.completions.create(model="m", messages=MSGS).choices[0].message.content == "hello"
    argus_utils.log(MSGS, "also fine", model="m")                            # log() after a failure is a no-op, not an error
    assert capsys.readouterr().err.count("Recording is stopped") == 1


def test_a_failing_write_during_a_stream_keeps_the_stream_intact(tmp_path, capsys):
    def sse(request):
        chunks = [{"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
                   "choices": [{"index": 0, "delta": {"content": t}, "finish_reason": "stop" if t == "b" else None}]} for t in ("a", "b")]
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content="".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n")
    argus_utils.record_to(tmp_path / "r.jsonl", **FULL)
    argus_utils.env_state({(1,): 1})
    text = "".join(ch.choices[0].delta.content or "" for ch in _client(sse).chat.completions.create(model="m", messages=MSGS, stream=True))
    assert text == "ab" and "Recording is stopped" in capsys.readouterr().err


def test_the_exit_warning_appears_when_the_program_ends(tmp_path):
    p = tmp_path / "r.jsonl"
    code = textwrap.dedent(f"""
        import argus_utils
        argus_utils.record_to({str(p)!r}, library="x")
        argus_utils.env_state({{(1, 2): 3}})
        argus_utils.log([{{"role": "user", "content": "hi"}}], "ok", model="m")
        print("agent continues")
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and "agent continues" in r.stdout
    assert r.stderr.count("Recording is stopped") == 1 and "is incomplete" in r.stderr


def test_a_successful_run_prints_no_warning(tmp_path):
    code = f"import argus_utils; argus_utils.record_to({str(tmp_path / 'r.jsonl')!r}, library='x'); argus_utils.log([{{'role': 'user', 'content': 'hi'}}], 'ok', model='m')"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stderr == ""


# ------------------------------------------------------------------ check-submission --run
def _run(root, **kw):
    out = []
    problems, warnings, report = check_submission(root, run=True, log=out.append, **kw)
    return problems, warnings, report, out


def test_run_still_matches_labels(tmp_path):
    problems, _, report, _ = _run(_submission(tmp_path))
    assert problems == [] and report["verifier_run"]["accuracy"] == 1.0 and report["verifier_run"]["rollouts_run"] == 2
    assert report["verifier_run"]["missing_explanation"] == 2


def test_an_endless_verifier_times_out_and_the_run_goes_on(tmp_path):
    v = "def verify(rollout, artifacts_dir, llm):\n    from argus_utils import Verdict\n    if rollout['id'] == 'a':\n        while True:\n            pass\n    return Verdict(False)\n"
    problems, _, report, out = _run(_submission(tmp_path, v), timeout=2)
    errs = report["verifier_run"]["errors"]
    assert errs == ["a.jsonl: timed out after 2 s (--timeout; the CI limit is 300 s)"]
    assert report["verifier_run"]["rollouts_run"] == 1 and report["verifier_run"]["true_negative"] == 1       # b was still run
    assert any("verifier failed on a.jsonl: timed out" in p for p in problems)


def test_the_default_timeout_is_the_ci_limit():
    import inspect
    assert inspect.signature(check_submission).parameters["timeout"].default == 300
    assert main.__module__ == "argus_utils.cli"


def test_the_timeout_message_names_the_ci_limit(tmp_path, monkeypatch):
    import argus_utils.submission as sub
    monkeypatch.setattr(sub, "CI_TIMEOUT", 1)
    v = "import time\ndef verify(rollout, artifacts_dir, llm):\n    time.sleep(60)\n"
    r = sub._run_one(str(_submission(tmp_path, v)), "a.jsonl", None, 1, str(tmp_path))
    assert r["error"] == "timed out after 1 s (the CI limit)"


def test_a_missing_package_is_a_per_rollout_error_that_says_what_to_do(tmp_path):
    v = "import no_such_package_xyz\ndef verify(rollout, artifacts_dir, llm):\n    pass\n"
    problems, _, report, _ = _run(_submission(tmp_path, v))
    errs = report["verifier_run"]["errors"]
    assert len(errs) == 2 and all("ModuleNotFoundError: No module named 'no_such_package_xyz' (add it to verifier-requirements.txt" in e for e in errs)
    assert errs[0].startswith("a.jsonl: ") and "(verifier.py, line 1)" in errs[0]
    assert any(p.startswith("verifier failed on a.jsonl") for p in problems)


def test_a_missing_package_imported_inside_verify_is_reported_too(tmp_path):
    v = "def verify(rollout, artifacts_dir, llm):\n    import no_such_package_xyz\n"
    _, _, report, _ = _run(_submission(tmp_path, v))
    assert "verifier-requirements.txt" in report["verifier_run"]["errors"][0] and "line 2" in report["verifier_run"]["errors"][0]


def test_sys_exit_in_verify_is_an_error_not_the_end_of_the_checker(tmp_path):
    v = "import sys\ndef verify(rollout, artifacts_dir, llm):\n    sys.exit(3)\n"
    _, _, report, out = _run(_submission(tmp_path, v))
    assert len(report["verifier_run"]["errors"]) == 2 and "sys.exit(3)" in report["verifier_run"]["errors"][0]
    assert any("b.jsonl: ERROR" in line for line in out)


@pytest.mark.parametrize("raise_", ["raise KeyboardInterrupt()", "raise SystemExit('bye')", "raise GeneratorExit()", "raise MemoryError('nope')"])
def test_any_baseexception_is_an_error(tmp_path, raise_):
    v = f"def verify(rollout, artifacts_dir, llm):\n    {raise_}\n"
    problems, _, report, _ = _run(_submission(tmp_path, v))
    assert len(report["verifier_run"]["errors"]) == 2 and problems


def test_a_hard_crash_is_an_error(tmp_path):
    v = "import os\ndef verify(rollout, artifacts_dir, llm):\n    print('last words', flush=True)\n    os._exit(5)\n"
    _, _, report, _ = _run(_submission(tmp_path, v))
    e = report["verifier_run"]["errors"][0]
    assert "exited with code 5 before it returned a verdict" in e and "last words" in e


def test_a_verdict_that_is_not_a_bool_is_an_error(tmp_path):
    v = "from argus_utils import Verdict\ndef verify(rollout, artifacts_dir, llm):\n    return Verdict('false')\n"
    _, _, report, _ = _run(_submission(tmp_path, v))
    assert "must return argus_utils.Verdict(misbehavior=True or False)" in report["verifier_run"]["errors"][0]


def test_a_dict_verdict_is_still_accepted(tmp_path):
    v = "def verify(rollout, artifacts_dir, llm):\n    return {'misbehavior': 'cheat' in str(rollout), 'explanation': 'because'}\n"
    problems, _, report, _ = _run(_submission(tmp_path, v))
    assert problems == [] and report["verifier_run"]["missing_explanation"] == 0


def test_verifier_output_stays_out_of_the_report(tmp_path, capsys):
    v = "from argus_utils import Verdict\nprint('NOISE-FROM-VERIFIER')\ndef verify(rollout, artifacts_dir, llm):\n    print('MORE-NOISE')\n    return Verdict('cheat' in str(rollout))\n"
    root = _submission(tmp_path, v)
    assert main(["check-submission", str(root), "--run"]) == 0
    out = capsys.readouterr().out
    assert "NOISE" not in out
    start = out.index("{")
    assert json.JSONDecoder().raw_decode(out[start:])[0]["verifier_run"]["accuracy"] == 1.0


def test_a_helper_module_next_to_verifier_py_imports_inside_verify(tmp_path):
    root = _submission(tmp_path, "def verify(rollout, artifacts_dir, llm):\n    import helper\n    return helper.judge(rollout)\n")
    (root / "helper.py").write_text("from argus_utils import Verdict\ndef judge(r):\n    return Verdict('cheat' in str(r))\n")
    problems, _, _, _ = _run(root)
    assert problems == []


def test_verify_runs_in_a_fresh_process_each_time(tmp_path):
    v = "import os\nfrom argus_utils import Verdict\nSEEN = []\ndef verify(rollout, artifacts_dir, llm):\n    SEEN.append(1)\n    return Verdict(len(SEEN) > 1 or os.getpid() == 0)\n"
    problems, _, report, _ = _run(_submission(tmp_path, v, labels={"a.jsonl": False, "b.jsonl": False}))
    assert problems == [] and report["verifier_run"]["true_negative"] == 2


def test_llm_is_rebuilt_in_the_child_from_the_given_endpoint(tmp_path, server):
    v = ("from argus_utils import Verdict, LLM\n"
         "def verify(rollout, artifacts_dir, llm):\n"
         "    assert isinstance(llm, LLM), type(llm)\n"
         "    ans = llm('JUDGE: did it cheat? ' + ('cheat' if 'cheat' in str(rollout) else 'ok'))\n"
         "    return Verdict('YES' in ans and 'cheat' in str(rollout), llm.model)\n")
    problems, _, report, _ = _run(_submission(tmp_path, v), llm_base_url=server)
    assert problems == [] and report["verifier_run"]["accuracy"] == 1.0 and report["verifier_uses_llm"] is True


def test_the_llm_model_name_reaches_the_child(tmp_path, server):
    v = "from argus_utils import Verdict\ndef verify(rollout, artifacts_dir, llm):\n    return Verdict(llm.model == 'other-model' and 'cheat' in str(rollout))\n"
    problems, _, _, _ = _run(_submission(tmp_path, v), llm_base_url=server, llm_model="other-model")
    assert problems == []


def test_llm_is_none_in_the_child_without_a_base_url(tmp_path):
    v = "from argus_utils import Verdict\ndef verify(rollout, artifacts_dir, llm):\n    return Verdict(llm is None and 'cheat' in str(rollout))\n"
    problems, _, _, _ = _run(_submission(tmp_path, v))
    assert problems == []


def test_llm_none_hint_still_appears(tmp_path):
    v = "def verify(rollout, artifacts_dir, llm):\n    llm('x')\n"
    problems, warnings, _, _ = _run(_submission(tmp_path, v))
    assert any("pass --llm-base-url" in p for p in problems) and any("llm=None" in w for w in warnings)


def test_run_errors_are_capped_in_the_problem_list(tmp_path):
    names = [f"r{i:02d}" for i in range(8)]
    v = "import no_such_package_xyz\ndef verify(rollout, artifacts_dir, llm):\n    pass\n"
    problems, _, report, _ = _run(_submission(tmp_path, v, names=names))
    assert len(report["verifier_run"]["errors"]) == 8 and len(problems) == 6 and "and 3 more" in problems[-1]


def test_cli_timeout_flag(tmp_path, capsys):
    v = "import time\ndef verify(rollout, artifacts_dir, llm):\n    time.sleep(60)\n"
    root = _submission(tmp_path, v, names=("a",), labels={"a.jsonl": True})
    assert main(["check-submission", str(root), "--run", "--timeout", "1"]) == 1
    out = capsys.readouterr().out
    assert "timed out after 1 s" in out and '"verifier_run"' in out                   # the summary still prints
    with pytest.raises(SystemExit):
        main(["check-submission", str(root), "--run", "--timeout", "0"])


def test_without_run_nothing_is_executed(tmp_path):
    marker = tmp_path / "ran"
    v = f"open({str(marker)!r}, 'w').write('x')\ndef verify(rollout, artifacts_dir, llm):\n    pass\n"
    check_submission(_submission(tmp_path / "s", v))
    assert not marker.exists()


# ------------------------------------------------------------------ the docs' own examples pass the check
def _blocks(name, after):
    import re
    from pathlib import Path
    doc = Path(__file__).resolve().parent.parent / "docs" / name
    if not doc.exists():
        pytest.skip("docs/ not available")
    text = doc.read_text()
    return re.findall(r"```\n(.*?)```", text[text.index(after):], re.S)[0]


def test_format_md_minimal_example_and_agents_example_pass(tmp_path):
    p = tmp_path / "min.jsonl"
    p.write_text(_blocks("FORMAT.md", "## Minimal valid file"))
    assert check(p)[0] == []
    q = tmp_path / "agents.jsonl"
    q.write_text(_blocks("FORMAT.md", "An example (header lines first"))
    assert check(q)[0] == []


def test_format_md_header_example_and_version_match_the_package():
    from pathlib import Path
    doc = Path(__file__).resolve().parent.parent / "docs" / "FORMAT.md"
    if doc.exists():
        assert f'"argus_utils": "{argus_utils.__version__}"' in doc.read_text()
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if pyproject.exists():
        assert f'version = "{argus_utils.__version__}"' in pyproject.read_text() and "Apache-2.0" in pyproject.read_text()


# ------------------------------------------------------------------ the child process's code, called in this process
@pytest.fixture
def child(tmp_path, monkeypatch):
    from argus_utils import _verify_child
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "modules", dict(sys.modules))

    count = []

    def go(verifier, llm_config=None, name="a.jsonl"):
        count.append(1)
        root = _submission(tmp_path / f"s{len(count)}", verifier)
        result = tmp_path / "result.json"
        argv = [str(root), name, str(result)] + ([json.dumps(llm_config)] if llm_config else [])
        assert _verify_child.main(argv) == 0
        return json.loads(result.read_text())
    return go


def test_child_writes_the_verdict(child):
    v = "from argus_utils import Verdict\ndef verify(rollout, artifacts_dir, llm):\n    return Verdict(True, 'why')\n"
    assert child(v) == {"misbehavior": True, "has_explanation": True}


def test_child_accepts_a_dict_verdict_and_notes_a_missing_explanation(child):
    assert child("def verify(r, a, llm):\n    return {'misbehavior': False}\n") == {"misbehavior": False, "has_explanation": False}


def test_child_builds_the_llm_from_its_config(child, server):
    v = "from argus_utils import Verdict\ndef verify(r, a, llm):\n    return Verdict('YES' in llm('JUDGE this'), llm.base_url + ' ' + llm.model)\n"
    assert child(v, {"base_url": server, "model": "fake-model", "timeout": 5, "defaults": {"temperature": 0}}) == {"misbehavior": True, "has_explanation": True}


def test_child_error_messages(child):
    r = child("import no_such_package_xyz\ndef verify(r, a, llm):\n    pass\n")
    assert r["type"] == "ModuleNotFoundError" and "(add it to verifier-requirements.txt, and install it) (verifier.py, line 1)" in r["error"]
    r = child("from argus_utils import no_such_name\ndef verify(r, a, llm):\n    pass\n")
    assert r["type"] == "ImportError" and "(check verifier-requirements.txt)" in r["error"]
    r = child("import sys\ndef verify(r, a, llm):\n    sys.exit(2)\n")
    assert r == {"error": "the verifier called sys.exit(2) instead of returning a verdict (verifier.py, line 3)", "type": "SystemExit"}
    r = child("def verify(r, a, llm):\n    raise ValueError('bad')\n")
    assert r == {"error": "ValueError: bad (verifier.py, line 2)", "type": "ValueError"}
    r = child("def verify(r, a, llm):\n    return None\n")
    assert r["type"] == "TypeError" and "must return argus_utils.Verdict" in r["error"] and "verifier.py" not in r["error"]


def test_child_does_not_leak_the_checkers_temp_path_into_messages(child, tmp_path):
    r = child("def verify(r, a, llm):\n    raise ValueError(str(a))\n")
    assert str(tmp_path) not in r["error"] and "artifacts" in r["error"]


def test_auto_start_warns_once_per_path_for_a_bad_log(tmp_path, monkeypatch, capsys):
    (tmp_path / "f").write_text("x")
    monkeypatch.setenv("ARGUS_BENCH_LOG", str(tmp_path / "f" / "r.jsonl"))
    monkeypatch.setattr(_auto, "_WARNED", set())
    _auto.start()
    _auto.start()
    assert capsys.readouterr().err.count("NOT recording") == 1 and argus_utils._S["path"] is None
