"""Run the 37 sample requests with several planner models and compare them.

For each model: run the planner (one run id per model), run the rule checks and, with
--judge, the LLM judge, score per-field agreement with dataset/sample_output.csv, and total
tokens and cost from the usage log. Writes code/evaluation/model_comparison.md.

  python code/evaluation/compare_models.py --batch
  python code/evaluation/compare_models.py --models claude-haiku-5-5,claude-opus-5-5 --cases <ids> --judge
  python code/evaluation/compare_models.py --report-only     # rebuild the report from earlier runs

Responses are cached, so re-running a model with an unchanged prompt costs nothing.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(REPO))

from agent import llm  # noqa: E402
from evaluation.agreement import FIELDS, mean_scores  # noqa: E402
from evaluation.main import evaluate, write_report  # noqa: E402
from evaluation.usage import load, summarize, tokens_of  # noqa: E402

DEFAULT_MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]
SAMPLES = REPO / "dataset" / "sample_marketing_requests.csv"
GOLD = REPO / "dataset" / "sample_output.csv"


def run_id_for(model: str, tag: str) -> str:
    return f"compare-{tag}-{model}"


def run_model(model: str, tag: str, batch: bool, cases: str | None):
    import importlib.util   # code/main.py by path (code/evaluation/main.py shares the module name)
    spec = importlib.util.spec_from_file_location("campaign_runner", CODE_DIR / "main.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    args = ["--mode", "llm", "--model", model, "--requests", str(SAMPLES), "--run", run_id_for(model, tag)]
    if batch:
        args.append("--batch")
    if cases:
        args += ["--cases", cases]
    runner.main(args)


def main(argv=None):
    ap = argparse.ArgumentParser(description="planner model comparison on the samples")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--tag", default="v1", help="label for this comparison (part of each run id)")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--cases", default=None)
    ap.add_argument("--judge", action="store_true", help="also run the LLM judge on each model's plans")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--out", default=str(CODE_DIR / "evaluation" / "model_comparison.md"))
    a = ap.parse_args(argv)
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    n_req = len(a.cases.split(",")) if a.cases else sum(1 for _ in csv.DictReader(open(SAMPLES, encoding="utf-8")))

    rows = []
    for m in models:
        rid = run_id_for(m, a.tag)
        run_dir = CODE_DIR / "runs" / rid
        if not a.report_only:
            llm.set_run_id(rid)
            run_model(m, a.tag, a.batch, a.cases)
        out_csv = run_dir / "output.csv"
        if not out_csv.exists():
            print(f"skip {m}: no {out_csv}")
            continue
        judge_path = None
        if a.judge:
            from evaluation.judge import run_judge
            judge_path = run_dir / "evaluation" / "judge.json"
            if not a.report_only or not judge_path.exists():
                llm.set_run_id(rid + "-judge")
                run_judge(SAMPLES, out_csv, judge_path, use_batch=a.batch,
                          cases=set(a.cases.split(",")) if a.cases else None)
        results = evaluate(SAMPLES, out_csv, GOLD, judge_path)
        if a.cases:
            results = [r for r in results if r["case_id"] in set(a.cases.split(","))]
        write_report(results, run_dir / "evaluation", f"samples, planner {m}", [])
        planner_use = summarize(load([rid]))["total"]
        judge_use = summarize(load([rid + "-judge"]))["total"]
        traces = [json.loads(p.read_text()) for p in (CODE_DIR / "traces" / rid).glob("*.json")] \
            if (CODE_DIR / "traces" / rid).exists() else []
        rows.append({"model": m, "means": mean_scores([r["gold"] for r in results if r.get("gold")]),
                     "verdicts": {v: sum(r["verdict"] == v for r in results) for v in ("PASS", "WARN", "FAIL")},
                     "judge": {v: sum(r.get("judge_verdict") == v for r in results) for v in ("pass", "minor", "major")},
                     "fallbacks": sum(1 for t in traces if t.get("fallback")),
                     "rounds": round(sum(t.get("rounds", 0) for t in traces) / len(traces), 2) if traces else None,
                     "usage": planner_use, "judge_usage": judge_use})

    lines = [f"# Planner model comparison on {n_req} sample requests", "",
             f"Comparison tag `{a.tag}`; requests per model: {n_req}. Agreement is the mean per-field match with "
             "dataset/sample_output.csv (see code/evaluation/agreement.py). Rule verdicts come from "
             "code/evaluation/main.py; judge verdicts from code/evaluation/judge.py.", "",
             "## Per-field agreement", "", "| Field | " + " | ".join(r["model"] for r in rows) + " |",
             "|---|" + "---|" * len(rows)]
    for f in FIELDS:
        lines.append(f"| {f} | " + " | ".join(str(r["means"][f][0]) for r in rows) + " |")
    lines += ["", "## Verdicts and behaviour", "", "| | " + " | ".join(r["model"] for r in rows) + " |",
              "|---|" + "---|" * len(rows),
              "| Rule PASS/WARN/FAIL | " + " | ".join(f"{r['verdicts']['PASS']}/{r['verdicts']['WARN']}/{r['verdicts']['FAIL']}" for r in rows) + " |",
              "| Judge pass/minor/major | " + " | ".join(f"{r['judge']['pass']}/{r['judge']['minor']}/{r['judge']['major']}" for r in rows) + " |",
              "| Engine fallbacks | " + " | ".join(str(r["fallbacks"]) for r in rows) + " |",
              "| Mean rounds per case | " + " | ".join(str(r["rounds"]) for r in rows) + " |",
              "", "## Tokens and cost (planner calls; judge listed separately)", "",
              "| | " + " | ".join(r["model"] for r in rows) + " |", "|---|" + "---|" * len(rows),
              "| Model calls | " + " | ".join(str(r["usage"]["calls"]) for r in rows) + " |",
              "| Input tokens | " + " | ".join(f"{r['usage']['input_tokens']:,}" for r in rows) + " |",
              "| Cache-read tokens | " + " | ".join(f"{r['usage']['cache_read_input_tokens']:,}" for r in rows) + " |",
              "| Output tokens | " + " | ".join(f"{r['usage']['output_tokens']:,}" for r in rows) + " |",
              "| Tokens per request | " + " | ".join(f"{tokens_of(r['usage']) / max(n_req, 1):,.0f}" for r in rows) + " |",
              "| Planner cost (USD) | " + " | ".join(f"{r['usage']['cost_usd']:.4f}" for r in rows) + " |",
              "| Cost per request (USD) | " + " | ".join(f"{r['usage']['cost_usd'] / max(n_req, 1):.5f}" for r in rows) + " |",
              "| Judge cost (USD) | " + " | ".join(f"{r['judge_usage']['cost_usd']:.4f}" for r in rows) + " |",
              "| Projected planner cost for 500 requests | " + " | ".join(f"{r['usage']['cost_usd'] / max(n_req, 1) * 500:.2f}" for r in rows) + " |",
              ""]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
