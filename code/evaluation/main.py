"""Evaluator for the campaign agent.

Runs deterministic checks on every plan in an ``output.csv`` and writes one verdict per
case to ``evaluation.md`` (plus a machine-readable ``evaluation.json``).

Checks, grouped as the problem statement asks:

* Evidence  - schema-valid evidence refs; every cited ID exists and was available at
  ``as_of``; the request/brief, the funded scopes and the outcome + secondary reports behind
  each funded pair are cited; IDs named in the question are addressed.
* Reasoning - decision metrics agree with values recomputed from the records; completed
  comparisons on the case deliveries are reported; a proposed test carries cost fields when
  the request prices one, and a deadline check when it gives a review date.
* Decision  - budget reconciles, scopes are eligible, scope and ad caps hold, funded pairs
  have confirmed primary and passing secondary results; on samples, allocations are scored
  against the worked plan.

An optional LLM judge (``--judge``) is added by ``judge.py`` once API access is available;
its findings are merged into the same verdict.

Usage:
  python code/evaluation/main.py --requests dataset/sample_marketing_requests.csv \
      --output code/runs/<run>/output.csv --gold dataset/sample_output.csv \
      --out-dir code/runs/<run>/evaluation
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR.parent))

from agent.context import allowed_source_ids, known_source_ids, referenced_ids  # noqa: E402
from agent.data import Dataset  # noqa: E402
from agent.metrics import pair_metrics  # noqa: E402
from agent.validator import Issue, col, validate  # noqa: E402
from agent.writer import check_file, read_output  # noqa: E402
from evaluation.agreement import FIELDS, agreement, mean_scores  # noqa: E402

PRICE_RE = re.compile(r"(per arm|each arm|setup fee|one-time fee|test slot|per test|\$\s?\d+[^.]*\barm)", re.I)
DATE_RE = re.compile(r"(review|read(?:out)?|result|decision)[^.]{0,60}\b(20\d\d-\d\d-\d\d|by [A-Z][a-z]+ \d{1,2})", re.I)


def _scope_id(item):
    s = item.get("scope")
    return s.get("scope_id") if isinstance(s, dict) else s


def evidence_checks(ds, req, plan, pairs) -> list[Issue]:
    out = []
    cited = {e.get("source_id") for e in col(plan, "evidence_refs") or [] if isinstance(e, dict)}
    text = json.dumps(plan, ensure_ascii=False)
    if req["case_id"] not in cited and req["campaign_id"] not in cited:
        out.append(Issue("warn", "evidence_coverage", "request/brief (case or campaign id) not cited"))
    by_pair = {(p.scope_id, p.ad_id): p for p in pairs}
    for a in col(plan, "allocations") or []:
        sid, ad = _scope_id(a), a.get("ad_variant_id")
        if sid not in cited:
            out.append(Issue("warn", "evidence_coverage", f"funded scope {sid} not cited"))
        p = by_pair.get((sid, ad))
        if p:
            if p.outcome_report_ids and not set(p.outcome_report_ids) & cited:
                out.append(Issue("warn", "evidence_coverage", f"{ad}@{sid}: outcome reports {p.outcome_report_ids} not cited"))
            if p.sec_report_ids and not set(p.sec_report_ids) & cited:
                out.append(Issue("warn", "evidence_coverage", f"{ad}@{sid}: secondary reports {p.sec_report_ids} not cited"))
    for rid in referenced_ids(req.get("question", "")):
        if rid not in text.replace(req.get("question", ""), ""):
            out.append(Issue("warn", "question_ids", f"{rid} is named in the question but not addressed"))
    return out


def reasoning_checks(ds, req, plan, pairs) -> list[Issue]:
    out = []
    comps = col(plan, "comparisons") or []
    q = req.get("question", "")
    deliv = [d for p in pairs for d in p.delivery_ids]
    visible_tests = [cid for cid, rows in ds.ab_tests_for_deliveries(deliv, req["as_of"]).items()
                     if all(r["visible"] for r in rows)]
    reported = {c.get("comparison_id") for c in comps if c.get("status") == "analyzed"}
    for cid in visible_tests:
        if cid not in reported and re.search(r"compar|a/b|test|arm", q, re.I):
            out.append(Issue("warn", "comparison", f"completed comparison {cid} on case deliveries not analyzed"))
    proposed = [c for c in comps if c.get("status") == "proposed"]
    if re.search(r"propose|follow-up|next test|a/b test|test (?:slot|design)", q, re.I) and not proposed:
        out.append(Issue("warn", "comparison", "question asks for a test but none is proposed"))
    if PRICE_RE.search(q):
        for c in proposed:
            for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget"):
                if k not in c:
                    out.append(Issue("warn", "test_cost", f"request prices the test but proposed test lacks {k}"))
    if DATE_RE.search(q):
        for c in proposed:
            if "fits_deadline" not in c:
                out.append(Issue("warn", "test_timing", "request gives a date for the result but fits_deadline is missing"))
    return out


def gold_score(plan, gold) -> dict:
    """Per-field agreement with the worked sample plan (see agreement.py)."""
    def key(a):
        return (a.get("ad_variant_id"), _scope_id(a), round(float(a.get("allocation_usd") or 0), 2))
    sc = agreement(plan, gold)
    sc["allocations"] = sorted(key(a) for a in col(plan, "allocations") or [] if isinstance(a, dict))
    sc["gold_allocations"] = sorted(key(a) for a in json.loads(gold["allocations_json"]))
    return sc


def verdict(issues: list[Issue], score: dict | None, judge_verdict: str | None = None) -> str:
    if any(i.severity == "error" for i in issues) or judge_verdict == "major":
        return "FAIL"
    if score is not None and not score["allocations_exact"]:
        return "WARN"
    if any(i.severity == "warn" for i in issues):
        return "WARN"
    return "PASS"


def evaluate(requests_path, output_path, gold_path=None, judge_path=None) -> list[dict]:
    ds = Dataset()
    reqs = list(csv.DictReader(open(requests_path, encoding="utf-8", newline="")))
    plans = read_output(output_path)
    gold = {r["case_id"]: r for r in csv.DictReader(open(gold_path, encoding="utf-8", newline=""))} if gold_path else {}
    judge = json.loads(Path(judge_path).read_text()) if judge_path and Path(judge_path).exists() else {}
    known = known_source_ids(ds)
    results = []
    for req in reqs:
        cid = req["case_id"]
        plan = plans.get(cid)
        if plan is None:
            results.append({"case_id": cid, "verdict": "FAIL", "issues": [str(Issue("error", "coverage", "no plan"))]})
            continue
        pairs = pair_metrics(ds, req)
        allowed = allowed_source_ids(ds, req)
        issues = validate(ds, req, plan, pairs=pairs, allowed=allowed, known=known)
        if not any(i.message.endswith("JSON array") or "must be a JSON array" in i.message for i in issues):
            issues += evidence_checks(ds, req, plan, pairs)
            issues += reasoning_checks(ds, req, plan, pairs)
        for j in judge.get(cid, {}).get("issues", []):
            issues.append(Issue(j.get("severity", "warn"), "judge:" + j.get("check", "reasoning"), j.get("message", "")))
        score = gold_score(plan, gold[cid]) if cid in gold else None
        jv = judge.get(cid, {}).get("verdict")
        results.append({"case_id": cid, "verdict": verdict(issues, score, jv), "issues": [str(i) for i in issues],
                        "checks": dict(Counter(f"{i.severity}:{i.check}" for i in issues)), "gold": score,
                        "judge_verdict": jv, "judge_scores": judge.get(cid, {}).get("scores"),
                        "judge_summary": judge.get(cid, {}).get("summary")})
    return results


def write_report(results: list[dict], out_dir: Path, run_label: str, file_problems: list[str]):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evaluation.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    v = Counter(r["verdict"] for r in results)
    checks = Counter()
    for r in results:
        checks.update(r.get("checks", {}))
    gold = [r["gold"] for r in results if r.get("gold")]
    lines = [f"# Evaluation: {run_label}", "",
             f"Cases: {len(results)}. PASS {v['PASS']}, WARN {v['WARN']}, FAIL {v['FAIL']}.", ""]
    if file_problems:
        lines += ["## Output file problems", ""] + [f"- {p}" for p in file_problems] + [""]
    if gold:
        means = mean_scores(gold)
        lines += ["## Agreement with the worked sample plans", "",
                  "Mean per-field agreement with dataset/sample_output.csv (n = cases where the field applies).", "",
                  "| Field | Agreement | n |", "|---|---|---|"]
        lines += [f"| {f} | {means[f][0]} | {means[f][1]} |" for f in FIELDS]
        lines.append("")
    jv = Counter(r.get("judge_verdict") for r in results if r.get("judge_verdict"))
    if jv:
        lines += ["## LLM judge", "", f"Judge verdicts: pass {jv['pass']}, minor {jv['minor']}, major {jv['major']}.", ""]
    lines += ["## Check counts", "", "| Check | Count |", "|---|---|"]
    lines += [f"| {k} | {c} |" for k, c in sorted(checks.items())] or ["| none | 0 |"]
    lines += ["", "## Verdict per case", "",
              "Verdicts: PASS = no rule broken and no warning; WARN = no hard rule broken but a warning "
              "(or, on samples, allocations differ from the worked plan); FAIL = a hard rule is broken "
              "(schema, budget, eligibility, caps, secondary limit, or evidence not available at as_of).", ""]
    for r in results:
        lines.append(f"### {r['case_id']}: {r['verdict']}")
        if r.get("gold"):
            g = r["gold"]
            lines.append(f"- Sample agreement: allocations exact={bool(g['allocations_exact'])}, "
                         f"funded-pair F1={g['funded_pairs_f1']}, metric values={g['metric_values']}, "
                         f"evidence recall={g['evidence_recall']}")
            if not g["allocations_exact"]:
                lines.append(f"  - plan {g['allocations']} vs worked {g['gold_allocations']}")
        if r.get("judge_summary"):
            lines.append(f"- Judge ({r.get('judge_verdict')}, scores {r.get('judge_scores')}): {r['judge_summary']}")
        for i in r["issues"][:12]:
            lines.append(f"- {i}")
        if len(r["issues"]) > 12:
            lines.append(f"- ... {len(r['issues']) - 12} more in evaluation.json")
        if not r["issues"]:
            lines.append("- All checks passed.")
        lines.append("")
    (out_dir / "evaluation.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--requests", default="dataset/marketing_requests.csv")
    ap.add_argument("--output", default="output.csv")
    ap.add_argument("--gold", default=None, help="worked plans to score against (sample_output.csv)")
    ap.add_argument("--judge", default=None, help="judge findings JSON from judge.py (read, or written with --run-judge)")
    ap.add_argument("--run-judge", action="store_true", help="run the LLM judge first (needs the API key)")
    ap.add_argument("--judge-batch", action="store_true", help="send judge requests as one Message Batch")
    ap.add_argument("--out-dir", default=str(CODE_DIR / "evaluation"))
    ap.add_argument("--label", default=None)
    a = ap.parse_args(argv)
    reqs = list(csv.DictReader(open(a.requests, encoding="utf-8", newline="")))
    problems = check_file(a.output, reqs)
    if a.run_judge:
        from evaluation.judge import run_judge
        a.judge = a.judge or str(Path(a.out_dir) / "judge.json")
        run_judge(a.requests, a.output, a.judge, use_batch=a.judge_batch)
    results = evaluate(a.requests, a.output, a.gold, a.judge)
    write_report(results, Path(a.out_dir), a.label or str(a.output), problems)
    v = Counter(r["verdict"] for r in results)
    print(f"{len(results)} cases: PASS {v['PASS']} WARN {v['WARN']} FAIL {v['FAIL']}; file problems: {len(problems)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
