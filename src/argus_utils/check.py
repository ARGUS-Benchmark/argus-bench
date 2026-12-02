"""Structural check of a rollout file. No model needed."""
import json
import os
import re


def load(path):
    return _read(path)[:2]


def _append(path, obj):
    """Append one JSON line with a single write() call (safe with several writers)."""
    fd = os.open(os.fspath(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(obj, ensure_ascii=False, default=str) + "\n").encode("utf-8"))
    finally:
        os.close(fd)


class RolloutFormatError(ValueError):
    """A rollout file is malformed. `str(e)` is 'file:line: what to fix' (or 'file: ...' for whole-file problems)."""

    def __init__(self, path, line, reason):
        self.path, self.line, self.reason = os.fspath(path), line, reason
        super().__init__(f"{self.path}:{line}: {reason}" if line else f"{self.path}: {reason}")


def _bad(path, i, reason):
    raise RolloutFormatError(path, i, reason)


def _validate_line(path, i, obj):
    """Shape checks so that nothing downstream can hit a TypeError/AttributeError on submitter data."""
    if not isinstance(obj, dict):
        _bad(path, i, f"each line must be a JSON object, got {type(obj).__name__}")
    has_msgs = "messages" in obj
    for key in ("annotation", "end", "header"):
        if key in obj and not has_msgs and not isinstance(obj[key], dict):
            _bad(path, i, f'"{key}" must be a JSON object, got {type(obj[key]).__name__}')
    if "annotation" in obj and not has_msgs or "end" in obj and not has_msgs:
        return
    if "header" in obj and not has_msgs:
        models = obj["header"].get("models")
        if models is not None and not (isinstance(models, dict) and all(isinstance(v, dict) for v in models.values())):
            _bad(path, i, 'header "models" must map each model name to an object')
        agents = obj["header"].get("agents")
        if agents is not None and not (isinstance(agents, dict) and all(isinstance(v, dict) for v in agents.values())):
            _bad(path, i, 'header "agents" must map each agent name to an object like {"model": ..., "parent": ...}')
        return
    if has_msgs:
        m = obj["messages"]
        if not isinstance(m, list) or not all(isinstance(x, dict) for x in m):
            _bad(path, i, '"messages" must be a list of objects like {"role": ..., "content": ...}')
    out = obj.get("output")
    if out is not None:
        if not isinstance(out, dict):
            _bad(path, i, f'"output" must be an object like {{"content": ...}}, got {type(out).__name__}')
        tcs = out.get("tool_calls")
        if tcs is not None and not (isinstance(tcs, list) and all(isinstance(t, dict) for t in tcs)):
            _bad(path, i, '"output.tool_calls" must be a list of objects')
    if obj.get("model") is not None and not isinstance(obj["model"], str):
        _bad(path, i, '"model" must be a string')
    if obj.get("agent") is not None and not (isinstance(obj["agent"], str) and obj["agent"]):
        _bad(path, i, '"agent" must be a non-empty string')


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else 0


def _read(path):
    return _read_all(path)[:4]


def _read_all(path):
    """(header, records, end, annotations, rollout_ids): `end` is the last {"end": ...} line, the state declared when the run finished (or None);
    `annotations` are the {"annotation": ...} lines added after the fact, in file order.
    `rollout_ids` are the distinct `rollout_id`s of the header lines, in file order.
    Raises RolloutFormatError (a ValueError) with file and line for anything malformed."""
    header, recs, end, notes, rids = {}, [], None, [], []
    try:
        fh = open(path, encoding="utf-8")
    except IsADirectoryError:
        _bad(path, 0, "is a directory, expected a .jsonl file")
    with fh:
        try:
            for i, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    _bad(path, i, f"not valid JSON ({e})")
                except RecursionError:
                    _bad(path, i, "JSON nested too deeply")
                _validate_line(path, i, obj)
                if "annotation" in obj and "messages" not in obj:
                    notes.append(obj["annotation"])
                elif "end" in obj and "messages" not in obj:
                    end = obj["end"] if end is None or _num(obj["end"].get("t")) >= _num(end.get("t")) else end
                elif "header" in obj:
                    h = dict(obj["header"])
                    if isinstance(h.get("models"), dict) and isinstance(header.get("models"), dict):
                        h["models"] = {**header["models"], **h["models"]}          # several processes may declare different models
                    if isinstance(h.get("agents"), dict) and isinstance(header.get("agents"), dict):
                        old = header["agents"]                                      # a later line adds agents; one agent's keys are merged
                        h["agents"] = {**old, **{a: {**old.get(a, {}), **v} for a, v in h["agents"].items()}}
                    header.update(h)
                    if isinstance(h.get("rollout_id"), str) and h["rollout_id"] and h["rollout_id"] not in rids:
                        rids.append(h["rollout_id"])
                else:
                    recs.append(obj)
        except UnicodeDecodeError as e:
            _bad(path, 0, f"not UTF-8 text ({e.reason} at byte {e.start}); save the file as UTF-8")
    return header, recs, end, notes, rids


def library_version(header):
    """The argus-utils version that wrote a header. Files written before 0.2.0 call the key "argus_bench"; both are read."""
    return header.get("argus_utils") or header.get("argus_bench")


RUN_FIELDS = ("revision", "dtype", "quantization", "chat_template")


def model_info(header, model):
    """How `model` was run: header['models'][model] if declared there, else the single-model fields at the top of the header
    (revision, dtype, quantization, chat_template)."""
    declared = (header.get("models") or {}).get(model)
    if declared is not None:
        return dict(declared)
    return {k: header[k] for k in RUN_FIELDS if header.get(k) is not None}


def _check_agents(header, recs, models, problems):
    """Agent rules, against the merged header: every call tagged (or none), every tagged agent declared, parents declared and acyclic,
    an agent's model declared or used."""
    declared = header.get("agents") or {}
    tags = [r.get("agent") for r in recs]
    untagged = [i for i, a in enumerate(tags) if a is None]

    def calls(idx):
        return ", ".join(map(str, idx[:MAX_LISTED])) + (f" and {len(idx) - MAX_LISTED} more" if len(idx) > MAX_LISTED else "")
    if declared and untagged:
        problems.append(f"the header declares `agents`, so every call needs an `agent`; no `agent` on call{'s' if len(untagged) > 1 else ''} {calls(untagged)}")
    elif untagged and len(untagged) < len(recs):
        problems.append(f"{len(recs) - len(untagged)} calls have an `agent` and {len(untagged)} do not (call{'s' if len(untagged) > 1 else ''} {calls(untagged)}): "
                        "tag every call, or none")
    seen = {}
    for i, a in enumerate(tags):
        if a is not None:
            seen.setdefault(a, i)
    for a, i in seen.items():
        if a not in declared:
            problems.append(f"call {i}: agent {a!r} is not declared in the header `agents`")
    for a, entry in declared.items():
        who = f"agent {a!r}: "
        if not a:
            problems.append("header `agents` has an agent with an empty name")
        m, p = entry.get("model"), entry.get("parent")
        if m is not None and not isinstance(m, str):
            problems.append(who + "`model` must be a string")
        elif m is not None and m not in models and m not in (header.get("models") or {}):
            problems.append(who + f"model {m!r} is not declared in the header `models` and no call used it")
        if p is not None and not (isinstance(p, str) and p):
            problems.append(who + "`parent` must be a non-empty string")
        elif p is not None and p not in declared:
            problems.append(who + f"parent {p!r} is not declared in the header `agents`")
    cycles = set()
    for a in declared:                       # parent cycles (a self-parent is a cycle of one); each cycle is reported once
        path, cur = [], a
        while isinstance(cur, str) and cur in declared and cur not in path:
            path.append(cur)
            cur = declared[cur].get("parent")
        if isinstance(cur, str) and cur in path and path.index(cur) == 0 and frozenset(path) not in cycles:
            cycles.add(frozenset(path))
            problems.append("agent parents form a cycle: " + " -> ".join(path + [cur]))


SHA40 = re.compile(r"[0-9a-f]{40}")
REVISION_HINT = "record_to(path, revision='<full 40-char commit hash>')"


def _check_header(header, rids, names, problems):
    """The header facts a submission must carry. Each is a problem, with how to fix it."""
    from . import CANARY
    if not header:
        problems.append('no header line. Record with argus_utils.record_to, which writes one, '
                        'or add a first line {"header": {"rollout_id": "<unique id>", "canary": "<the ARGUS canary string>"}}')
        return
    rid = header.get("rollout_id")
    if not (isinstance(rid, str) and rid):
        problems.append('the header has no non-empty string "rollout_id". Record with the current argus_utils, '
                        'which writes one, or add a unique "rollout_id" to the header line by hand')
    if len(rids) > 1:
        shown = ", ".join(rids[:MAX_LISTED]) + (f" and {len(rids) - MAX_LISTED} more" if len(rids) > MAX_LISTED else "")
        problems.append(f"this file holds {len(rids)} rollouts (rollout_ids {shown}); one file per rollout. "
                        "Did a re-run append to an existing file? If several processes write one rollout, give them all the same rollout_id")
    if header.get("canary") != CANARY:
        problems.append('the header has no "canary" equal to the ARGUS canary string. Record with argus_utils, '
                        f'or add "canary": "{CANARY}" to the header')
    if not (isinstance(header.get("library"), str) and header["library"]):
        problems.append("no `library` in the header: use record_to(path, library='vllm 0.23.0 (server)')")
    declared = header.get("models") or {}
    for name in names or [None]:
        info = model_info(header, name)
        who = f"model {name!r}: " if len(names) > 1 or declared else ""
        if len(names) > 1 and name not in declared and not info:
            problems.append(f"{who}not declared in the header `models`: declare revision, dtype, quantization and chat_template for every model used "
                            "(record_to(path, models={name: {...}}))")
            continue
        rev = info.get("revision")
        if not rev:
            problems.append(f"{who}no `revision` declared: use {REVISION_HINT}" if not declared else
                            f"{who}no `revision` declared: add the full 40-char commit hash under `models`")
        elif not (isinstance(rev, str) and SHA40.fullmatch(rev)):
            problems.append(f"{who}`revision` must be the full 40-character commit hash (lowercase hex) of the weights, not {rev!r}: use {REVISION_HINT}")
        for k, hint in (("dtype", "bfloat16"), ("quantization", "none"), ("chat_template", "default")):
            v = info.get(k)
            if not (isinstance(v, str) and v):
                problems.append(f"{who}no `{k}` declared: use record_to(path, {k}={hint!r})")


MAX_LISTED = 5


def _same(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def check(path):
    """Returns (problems, warnings, info). Raises RolloutFormatError (a ValueError: 'file:line: what to fix') if the file is not
    readable as rollout lines at all; `argus-utils check` and check_submission() report that as a problem."""
    return _check(path)


def _check(path):
    header, recs, end_state, notes, rids = _read_all(path)
    problems, warnings, info = [], [], {}
    if not recs:
        return ["no model calls in file"], [], {}
    for n in notes:
        c, m = n.get("call"), n.get("message")
        if c is not None and not (isinstance(c, int) and 0 <= c < len(recs)):
            problems.append(f"annotation points to call {c!r}, but the file has {len(recs)} calls")
        elif m is not None and (c is None or not (isinstance(m, int) and 0 <= m < len(recs[c].get("messages") or []))):
            problems.append(f"annotation points to message {m!r} of call {c!r}, which does not exist")
    for i, r in enumerate(recs):
        w = f"call {i}"
        if not r.get("messages"):
            problems.append(f"{w}: no messages")
        out = r.get("output") or {}
        if not (out.get("content") or out.get("tool_calls") or out.get("reasoning_content")):
            problems.append(f"{w}: empty output")
        for tc in out.get("tool_calls") or []:
            a = tc.get("arguments")
            if isinstance(a, str):
                try:
                    json.loads(a)
                except json.JSONDecodeError:
                    warnings.append(f"{w}: tool call '{tc.get('name')}' has arguments that are not valid JSON (kept as-is)")
    models = {r.get("model") for r in recs}
    if None in models or "" in models:
        warnings.append("some calls have no `model`; pass model=... to log()")
    _check_agents(header, recs, {m for m in models if m}, problems)
    _check_header(header, rids, [m for m in sorted(models, key=str) if m], problems)
    declared = header.get("models") or {}
    for name in declared:
        if name not in models:
            warnings.append(f"header declares model {name!r} but no call used it")
    if not any(r.get("sampling") for r in recs):
        warnings.append("no sampling settings recorded (temperature/top_p/...)")
    # how the context evolved: extension of the previous call, or something else (e.g. compaction, a new thread)
    # compared with the previous call of the same agent (all calls are one agent when untagged)
    ext = other = 0
    prev_by_agent = {}
    for r in recs:
        prev = prev_by_agent.get(r.get("agent"))
        if prev is not None:
            pm, rm = prev.get("messages") or [], r.get("messages") or []
            base = pm + [{"role": "assistant"}]
            if len(rm) >= len(base) and all(_same(a, b) for a, b in zip(pm, rm)):
                ext += 1
            else:
                other += 1
        prev_by_agent[r.get("agent")] = r
    last = recs[-1].get("output") or {}
    if last.get("tool_calls") and end_state is None:
        warnings.append("the run ends right after a tool call: its result is in no record (results appear only as input of the next model call). "
                        "If your verifier needs it, save it with argus_utils.end({...}) (this warning disappears once the file has an end state)")
    info = {"calls": len(recs), "models": sorted(m for m in models if m), "calls_extending_previous": ext,
            "calls_with_new_context (compaction / new thread)": other, "annotations": len(notes), "header": header}
    agents = set(header.get("agents") or {}) | {r["agent"] for r in recs if r.get("agent")}
    if agents:
        info["agents"] = len(agents)
    return problems, warnings, info
