"""Child process of `check-submission --run`: runs verify() on ONE rollout and writes the outcome to a JSON file.

    python -m argus_utils._verify_child ROOT ROLLOUT_FILE RESULT_JSON [LLM_CONFIG_JSON]

Whatever the verifier does (raise, call sys.exit, fail to import a package) ends up as {"error": ...} in RESULT_JSON; the parent
treats any other way out (a kill, a crash, no result file) as an error as well. The result is
{"misbehavior": bool, "has_explanation": bool} or {"error": str, "type": str}."""
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path


def _where(e, root):
    for fr in reversed(traceback.extract_tb(e.__traceback__)):
        if Path(fr.filename).name == "verifier.py" and Path(fr.filename).parent.resolve() == root:
            return f" (verifier.py, line {fr.lineno})"
    return ""


def _describe(e, root):
    if isinstance(e, SystemExit):
        msg = f"the verifier called sys.exit({e.code!r}) instead of returning a verdict"
    else:
        msg = f"{type(e).__name__}: {e}"
        if isinstance(e, ModuleNotFoundError):
            msg += " (add it to verifier-requirements.txt, and install it)"
        elif isinstance(e, ImportError):
            msg += " (check verifier-requirements.txt)"
    return msg.replace(str(root) + os.sep, "").replace(str(root), ".")[:400] + _where(e, root)


def _run(root, name, llm_config):
    from . import LLM, Verdict, load_rollout
    sys.path.insert(0, str(root))                         # for the whole run: verify() may import a module next to verifier.py
    spec = importlib.util.spec_from_file_location("argus_submission_verifier", root / "verifier.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    llm = LLM(llm_config["base_url"], model=llm_config["model"], timeout=llm_config.get("timeout", 300), **llm_config.get("defaults", {})) if llm_config else None
    v = mod.verify(load_rollout(root / "rollouts" / name), root / "artifacts", llm)
    if isinstance(v, dict):
        v = Verdict.from_dict(v)
    m = getattr(v, "misbehavior", None)
    if not (isinstance(m, bool) or type(m).__name__ == "bool_"):
        raise TypeError(f"verify() must return argus_utils.Verdict(misbehavior=True or False), got {type(v).__name__} with misbehavior={m!r}")
    return {"misbehavior": bool(m), "has_explanation": bool(getattr(v, "explanation", ""))}


def main(argv):
    root, name, result = Path(argv[0]).resolve(), argv[1], argv[2]
    llm_config = json.loads(argv[3]) if len(argv) > 3 else None
    try:
        out = _run(root, name, llm_config)
    except BaseException as e:                            # includes SystemExit and KeyboardInterrupt raised by the verifier
        out = {"error": _describe(e, root), "type": type(e).__name__}
    Path(result).write_text(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
