"""Started by argus_utils.pth in every Python process whose environment has ARGUS_BENCH_LOG set."""
import json
import os
import sys
import warnings

_WARNED = set()


def start():
    path = os.environ.get("ARGUS_BENCH_LOG")
    if not path:
        return
    try:
        meta = json.loads(os.environ.get("ARGUS_BENCH_META") or "{}")
    except ValueError:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    for k in ("agent", "agent_parent"):          # a bad value must not stop the agent from running
        if k in meta and not (isinstance(meta[k], str) and meta[k]):
            warnings.warn(f"argus_utils: ARGUS_BENCH_META {k!r} must be a non-empty string; ignored", stacklevel=1)
            del meta[k]
    if "agent" not in meta:
        meta.pop("agent_parent", None)
    try:
        import argus_utils
        argus_utils.record_to(os.path.abspath(path), _quiet=True, **meta)
    except Exception as e:                      # this runs in every Python process that has the variable: warn (once), never crash it
        if path in _WARNED:
            return
        _WARNED.add(path)
        print(f"argus_utils: warning: ARGUS_BENCH_LOG={path!r} could not be used, so this process is NOT recording ({type(e).__name__}: {e})",
              file=sys.stderr)
