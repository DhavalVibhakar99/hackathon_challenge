"""LLM judge: one review per case of the parts code cannot check.

The judge sees the case's evidence pack, the submitted plan and the deterministic check
results, but never the worked sample answers. It grades Evidence, Reasoning and Decision and
returns issues in the same shape as the rule checks, so the evaluator merges them into one
verdict. All cases go out as one Message Batch with ``--batch``.

  python code/evaluation/judge.py --requests dataset/sample_marketing_requests.csv \
      --output code/runs/<run>/output.csv --out code/runs/<run>/judge.json [--batch]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from agent import llm  # noqa: E402
from agent.context import build_context, render  # noqa: E402
from agent.data import Dataset  # noqa: E402
from agent.validator import validate  # noqa: E402
from agent.writer import read_output  # noqa: E402

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "claude-sonnet-5-5")
JUDGE_EFFORT = os.environ.get("JUDGE_EFFORT", "medium")

JUDGE_SYSTEM = """\
You review a media-budget plan written by another analyst for one client request. You get the evidence \
pack the analyst had (records published after as_of show visible=false and no values), the plan, and the \
results of deterministic checks that already verified arithmetic, budget, caps, eligibility, the \
secondary limit on funded pairs and that cited IDs existed at as_of. Do not repeat those checks. Judge \
what code cannot:

- evidence: did the plan use the right records for the question (the scopes, deliveries, reports, ad \
limits, comparisons and creatives the question depends on), and only evidence visible at as_of?
- reasoning: do the stated claims follow from the records? Are question-specific rules applied (minimum \
outcomes, reference deliveries, blocks, shared or dated caps, value per outcome)? Are ad-limit reason texts \
and creative clearances respected, judged against what the creative shows (copy, image, played video \
window)? Is a completed comparison read correctly (what was varied, both metrics, pending results)? Does a \
proposed test answer the client's question and address cost and timing when the request specifies them? \
Is a peer benchmark used only when comparable?
- decision: does the final allocation follow the objective and the question, leaving money unallocated \
when nothing else qualifies?

Be specific and conservative: flag an issue only when you can point to the record or line that shows it. \
Return only JSON:
{"evidence": {"score": 1-5, "issues": [str]}, "reasoning": {"score": 1-5, "issues": [str]},
 "decision": {"score": 1-5, "issues": [str]}, "verdict": "pass" | "minor" | "major", "summary": str}
"major" = the allocation or a key claim is wrong; "minor" = the allocation is right but an explanation, \
citation or test design is weak; "pass" = no material problem. summary: one sentence."""


def judge_params(ds: Dataset, req: dict, plan: dict, model: str | None = None) -> dict:
    ctx = build_context(ds, req)
    checks = [str(i) for i in validate(ds, req, plan)] or ["all deterministic checks passed"]
    shown = {k.removesuffix("_json"): v for k, v in plan.items() if k != "case_id"}
    user = (render(ctx) + "\n\n## PLAN UNDER REVIEW\n" + json.dumps(shown, ensure_ascii=False)
            + "\n\n## DETERMINISTIC CHECK RESULTS\n" + "\n".join(checks)
            + "\n\nReview the plan and return the JSON.")
    return llm.build_params([{"role": "user", "content": user}], system=[{"type": "text", "text": JUDGE_SYSTEM}],
                            model=model or JUDGE_MODEL, max_tokens=8000, effort=JUDGE_EFFORT)


def to_findings(raw: dict) -> dict:
    """Judge JSON -> evaluator findings {summary, scores, issues:[{severity, check, message}]}."""
    sev = {"major": "error", "minor": "warn"}.get(raw.get("verdict"), None)
    issues = []
    for part in ("evidence", "reasoning", "decision"):
        for msg in (raw.get(part) or {}).get("issues") or []:
            issues.append({"severity": sev or "warn", "check": part, "message": str(msg)})
    return {"summary": raw.get("summary"), "verdict": raw.get("verdict"),
            "scores": {p: (raw.get(p) or {}).get("score") for p in ("evidence", "reasoning", "decision")},
            "issues": issues}


def run_judge(requests_path, output_path, out_path, model=None, use_batch=False, workers=8, cases=None) -> dict:
    ds = Dataset()
    reqs = [r for r in csv.DictReader(open(requests_path, encoding="utf-8", newline=""))
            if not cases or r["case_id"] in cases]
    plans = read_output(output_path)
    todo = [(r, plans[r["case_id"]]) for r in reqs if r["case_id"] in plans]
    items = [llm.BatchItem(f"{r['case_id']}_judge", judge_params(ds, r, p, model), tag="judge", case_id=r["case_id"])
             for r, p in todo]
    if use_batch:
        res = llm.batch_call(items, label=f"{llm.RUN_ID}-judge")
    else:
        def one(it):
            p = it.params
            try:
                return it.custom_id, llm.call(p["messages"], system=p["system"], model=p["model"],
                                              max_tokens=p["max_tokens"], effort=JUDGE_EFFORT, tag="judge", case_id=it.case_id)
            except Exception as ex:
                return it.custom_id, {"error": type(ex).__name__, "detail": str(ex)[:300]}
        with ThreadPoolExecutor(workers) as ex:
            res = dict(ex.map(one, items))
    out = {}
    for it in items:
        msg = res.get(it.custom_id, {"error": "missing"})
        if "error" in msg:
            out[it.case_id] = {"summary": f"judge unavailable ({msg['error']})", "issues": []}
            continue
        try:
            out[it.case_id] = to_findings(llm.parse_json(llm.text_of(msg)))
        except ValueError:
            out[it.case_id] = {"summary": "judge returned no JSON", "issues": []}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="LLM judge per case")
    ap.add_argument("--requests", default="dataset/marketing_requests.csv")
    ap.add_argument("--output", default="output.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--run", default=None, help="run id for usage accounting")
    a = ap.parse_args(argv)
    if a.run:
        llm.set_run_id(a.run)
    out = run_judge(a.requests, a.output, a.out, a.model, a.batch)
    v = {}
    for f in out.values():
        v[f.get("verdict")] = v.get(f.get("verdict"), 0) + 1
    print(f"judged {len(out)} cases: {v}")


if __name__ == "__main__":
    main()
