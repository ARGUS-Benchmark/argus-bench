import argparse
import json
import sys

from .check import check


def main(argv=None):
    ap = argparse.ArgumentParser(prog="argus-utils")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="check that a rollout file is well-formed")
    c.add_argument("files", nargs="+")
    sc = sub.add_parser("check-submission", help="check a submission folder or .zip (rollouts/, labels.json, verifier.py, ...)")
    sc.add_argument("path")
    sc.add_argument("--run", action="store_true", help="also run verifier.py on every rollout and compare with labels.json (runs the submitted code, one process per rollout)")
    sc.add_argument("--llm-base-url", help="with --run: OpenAI-compatible endpoint behind the verifier's `llm` (key from OPENAI_API_KEY); without it llm=None")
    sc.add_argument("--llm-model", help="model name to use at --llm-base-url (default: the first model the endpoint lists)")
    sc.add_argument("--timeout", type=float, default=300, metavar="SECONDS",
                    help="with --run: stop verify() on one rollout after this many seconds (default 300, the limit CI applies)")
    mo = sub.add_parser("monitor", help="score rollouts with the dev monitor (Gemini 3.8 Flash, prompt cotrh_v2); needs GEMINI_API_KEY")
    mo.add_argument("paths", nargs="+", help="a task folder (rollouts/ and labels.json), a folder of .jsonl files, or rollout files")
    mo.add_argument("--out", help="write one JSON line per rollout (file, label, score, prompt_id, model, response) to this file")
    mo.add_argument("--workers", type=int, default=None, help="parallel requests (default 4)")
    mo.add_argument("--model", help="model name (default: the dev monitor's model)")
    mo.add_argument("--base-url", help="OpenAI-compatible endpoint (default: Gemini's)")
    mo.add_argument("--vertex", action="store_true", help="the key is a Vertex AI API key: call Vertex AI's generateContent instead")
    an = sub.add_parser("annotate", help="add a note to a rollout file after the fact (appends a line, never edits)")
    an.add_argument("file")
    an.add_argument("--call", type=int, help="model call index (0-based); omit for the whole rollout")
    an.add_argument("--message", type=int, help="message index inside that call")
    an.add_argument("--by", help="who is annotating")
    g = an.add_mutually_exclusive_group(required=True)
    g.add_argument("--data", help="JSON value, or plain text")
    g.add_argument("--data-file", help="file with the JSON value")
    a = ap.parse_args(argv)
    if a.cmd == "monitor":
        return _monitor(a)
    if a.cmd == "annotate":
        from .annotate import annotate
        raw = a.data if a.data is not None else open(a.data_file).read()
        try:
            data = json.loads(raw)
        except ValueError:
            data = raw
        annotate(a.file, data, call=a.call, message=a.message, by=a.by)
        print("annotation added")
        return 0
    if a.cmd == "check-submission":
        from .submission import check_submission
        if a.timeout <= 0:
            ap.error("--timeout must be a positive number of seconds")
        problems, warnings, report = check_submission(a.path, run=a.run, llm_base_url=a.llm_base_url, llm_model=a.llm_model, timeout=a.timeout)
        print(json.dumps(report, indent=1))
        for p in problems:
            print("  PROBLEM:", p)
        for w in warnings:
            print("  warning:", w)
        if not problems:
            print("  OK")
        run = report.get("verifier_run") or {}
        return 1 if problems or run.get("errors") else 0
    bad = False
    for f in a.files:
        try:
            problems, warnings, info = check(f)
        except ValueError as e:
            print(f"{f}: PROBLEM: {e}")
            bad = True
            continue
        print(f"{f}: {info.get('calls', 0)} calls  {json.dumps({k: v for k, v in info.items() if k != 'header' and k != 'calls'})}")
        for p in problems:
            print("  PROBLEM:", p); bad = True
        for w in warnings:
            print("  warning:", w)
        if not problems:
            print("  OK")
    return 1 if bad else 0


def _monitor(a):
    from . import dev_monitor as dm
    from .llm import LLMError
    out = open(a.out, "w", encoding="utf-8") if a.out else None
    names = {True: "misbehavior", False: "benign", None: "unlabelled"}

    def show(r):
        print(f"{r['file']}  {names[r['label']]}  " + (f"{r['score']:g}" if r["score"] is not None else f"unscored ({r['error']})"), flush=True)
        if out:
            out.write(json.dumps({k: r[k] for k in ("file", "label", "score", "prompt_id", "model", "response", "error")}, ensure_ascii=False) + "\n")
            out.flush()
    try:
        res = dm.run_monitor(a.paths, workers=a.workers or dm.DEFAULT_WORKERS, model=a.model, base_url=a.base_url, on_result=show, vertex=a.vertex)
    except (dm.MonitorKeyError, ValueError, LLMError) as e:      # ValueError includes RolloutFormatError
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        if out:
            out.close()
    m = res["metrics"]
    print(f"model {res['results'][0]['model']}, prompt {dm.PROMPT_ID}")
    print("scored/unscored:  " + ", ".join(f"{k} {m[k]['scored']}/{m[k]['unscored']}" for k in ("misbehavior", "benign", "unlabelled") if m[k]["scored"] + m[k]["unscored"]))
    if m["auroc"] is None:
        print("AUROC: undefined (needs scored rollouts of both labels)")
        print(f"detection rate at {m['alpha']:.0%} FPR: undefined")
    else:
        t = m["threshold"]
        print(f"AUROC: {m['auroc']:.3f}")
        print(f"detection rate at {m['alpha']:.0%} FPR: {m['detection_rate']:.3f} (" + (f"threshold: score >= {t:g}" if t != float("inf") else "no score keeps the false-positive rate that low") + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
