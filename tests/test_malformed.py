"""Malformed submitter data: check_submission reports problems; check/load/load_rollout raise one clear RolloutFormatError (a ValueError)."""
import json

import pytest

from argus_bench import RolloutFormatError, load_rollout
from argus_bench.check import check, load
from argus_bench.submission import check_submission

GOOD = {"messages": [{"role": "user", "content": "hi"}], "output": {"content": "ok"}, "model": "m"}
BAD_LINES = ["5", "null", "[1]", '{"end":5}', '{"header":5}', '{"messages":5}', '{"messages":[1,2],"output":{"content":"x"}}',
             json.dumps({**GOOD, "output": "x"}), json.dumps({**GOOD, "model": ["a"]}),
             json.dumps({**GOOD, "output": {"content": "x", "tool_calls": [1]}}), '{"annotation":5}',
             '{"header":{"models":5}}', "[" * 100_000, '{"a":' * 100_000]


def _rollout(tmp_path, bad):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(GOOD) + "\n" + bad + "\n")
    return p


@pytest.mark.parametrize("bad", BAD_LINES)
def test_bad_line_raises_rolloutformaterror(tmp_path, bad):
    p = _rollout(tmp_path, bad)
    with pytest.raises(RolloutFormatError, match="r.jsonl:2:"):
        check(p)
    with pytest.raises(RolloutFormatError, match="r.jsonl:2:"):
        load_rollout(p)
    with pytest.raises(RolloutFormatError):
        load(p)


def test_deep_nesting_message_names_the_cause(tmp_path):
    with pytest.raises(RolloutFormatError, match="r.jsonl:2: JSON nested too deeply"):
        check(_rollout(tmp_path, "[" * 100_000))


def test_record_without_messages_does_not_crash(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(GOOD) + "\n" + json.dumps({"output": {"content": "x"}}) + "\n")
    assert any("no messages" in x for x in check(p)[0])


def test_non_utf8_and_empty_and_directory(tmp_path):
    p = tmp_path / "b.jsonl"
    p.write_bytes(b'\xff\xfe{"messages": []}\n')
    for f in (check, load_rollout):
        with pytest.raises(RolloutFormatError, match="UTF-8"):
            f(p)
    e = tmp_path / "e.jsonl"
    e.write_text("")
    assert check(e)[0] == ["no model calls in file"]
    d = tmp_path / "x.jsonl"
    d.mkdir()
    with pytest.raises(RolloutFormatError, match="directory"):
        check(d)


def _sub(tmp_path, labels=None, rollouts=None, raw_labels=None):
    (tmp_path / "rollouts").mkdir()
    for name, text in (rollouts if rollouts is not None else {"a.jsonl": json.dumps(GOOD) + "\n"}).items():
        if text is None:
            (tmp_path / "rollouts" / name).mkdir()
        elif isinstance(text, bytes):
            (tmp_path / "rollouts" / name).write_bytes(text)
        else:
            (tmp_path / "rollouts" / name).write_text(text)
    (tmp_path / "labels.json").write_text(raw_labels if raw_labels is not None else json.dumps(labels))
    (tmp_path / "verifier.py").write_text("def verify(rollout, artifacts_dir, llm):\n    return None\n")
    (tmp_path / "verifier-requirements.txt").write_text("")
    return tmp_path


@pytest.mark.parametrize("labels", [[], [True], None, 0, "", {}, {"a.jsonl": "yes"}, {"a.jsonl": 1}, {"a.jsonl": None}])
def test_bad_labels_json(tmp_path, labels):
    problems, _, _ = check_submission(_sub(tmp_path, labels))
    assert any(p.startswith("labels.json") for p in problems)
    if labels == {}:
        assert "labels.json is empty" in problems


def test_deeply_nested_labels(tmp_path):
    problems, _, _ = check_submission(_sub(tmp_path, raw_labels="[" * 100_000))
    assert any(p.startswith("labels.json") for p in problems)


def test_submission_reports_every_bad_rollout(tmp_path):
    rollouts = {"dir.jsonl": None, "bin.jsonl": b"\xff\xfe\n", "deep.jsonl": "[" * 100_000 + "\n", "five.jsonl": "5\n", "empty.jsonl": ""}
    problems, _, _ = check_submission(_sub(tmp_path, {k: False for k in rollouts}, rollouts))
    for k in rollouts:
        assert any(p.startswith(f"rollouts/{k}") for p in problems), k
    assert any(p.startswith("rollouts/deep.jsonl:1:") and "too deeply" in p for p in problems)
