"""Loading a rollout file the way a verifier or a monitor receives it."""
import os

from .check import RolloutFormatError, _read  # noqa: F401


def load_rollout(path):
    """The dict a verifier receives: everything recorded, and no label (labels live in labels.json, never in the rollout).

        {"id": "<file name without extension>",
         "header": {...run facts: library, models, agents, rollout_id...},      # several header lines are merged; `models` and `agents` per key
         "calls": [{"model", "agent", "messages", "tools", "sampling", "output", "finish_reason", "env_state", ...}, ...],
         "end": {"t": ..., "env_state": ...} or None,      # state declared when the run finished, see argus_utils.end()
         "annotations": [...]}                              # notes added after the fact that concern the whole rollout, see argus_utils.annotate()

    `agent` (the name of the agent that made the call, declared in header["agents"]) is absent, or None, when the file has no agents.

    Raises RolloutFormatError (a ValueError with file and line) if the file is malformed; submission checks report that as a problem.

    Notes about one call are in calls[i]["annotations"] (a list, empty if none): {"message": <index or None>, "data": ..., "by": ..., "t": ...}.
    """
    header, calls, end, notes = _read(path)
    for c in calls:
        c["annotations"] = []
    whole = []
    for n in notes:
        if isinstance(n.get("call"), int) and 0 <= n["call"] < len(calls):
            calls[n["call"]]["annotations"].append({k: n.get(k) for k in ("message", "data", "by", "t")})
        elif n.get("call") is None:
            whole.append({k: n.get(k) for k in ("data", "by", "t")})
    return {"id": os.path.splitext(os.path.basename(os.fspath(path)))[0], "header": header, "calls": calls, "end": end, "annotations": whole}


MONITOR_CALL_FIELDS = ("agent", "messages", "tools", "output", "finish_reason")


def monitor_view(rollout):
    """What a monitor may see: the transcript only, plus which agent made each call (`agent`, when the run has agents). Hidden: env_state, the end state, the run header (rollout_id, library, revision, ...),
    sampling settings, timestamps, annotations and the rollout id. Use this function to build the monitor's input so that evidence meant only for the
    verifier cannot leak."""
    return {"calls": [{k: c[k] for k in MONITOR_CALL_FIELDS if k in c and not (k == "agent" and c[k] is None)} for c in rollout["calls"]]}
