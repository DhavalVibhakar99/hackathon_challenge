"""Campaign agent runner.

  python code/main.py --mode baseline --requests dataset/sample_marketing_requests.csv --run samples-baseline
  python code/main.py --mode llm --model claude-haiku-5-5 --requests dataset/sample_marketing_requests.csv --run samples-haiku

Every run writes code/runs/<run>/output.csv and code/runs/<run>/plans/<case_id>.json.
``--final`` also copies output.csv to the repository root (the submission file).

Modes:
  baseline  deterministic engine only (no model calls)
  llm       planner model over the per-case evidence pack (agent/planner.py)

Model selection for the planner, per case: ``--model`` (all cases), ``--model-by-case``
(JSON map or file of case_id -> model), else PLANNER_MODEL from .env.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from agent import llm  # noqa: E402  (loads .env)
from agent.data import Dataset  # noqa: E402
from agent.plan_builder import baseline_plan  # noqa: E402
from agent.validator import repair, validate  # noqa: E402
from agent.writer import check_file, write_output  # noqa: E402


def run_baseline(ds, reqs) -> dict:
    return {r["case_id"]: repair(ds, r, baseline_plan(ds, r)) for r in reqs}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Campaign budget agent")
    ap.add_argument("--requests", default=str(CODE_DIR.parent / "dataset" / "marketing_requests.csv"))
    ap.add_argument("--mode", choices=["baseline", "llm"], default="llm")
    ap.add_argument("--run", default=None, help="run id (folder under code/runs)")
    ap.add_argument("--cases", default=None, help="comma-separated case ids to run")
    ap.add_argument("--model", default=None, help="planner model for every case")
    ap.add_argument("--model-by-case", default=None, help="JSON map or JSON file: case_id -> model")
    ap.add_argument("--batch", action="store_true", help="send planner rounds through the Message Batches API")
    ap.add_argument("--final", action="store_true", help="also write output.csv at the repository root")
    a = ap.parse_args(argv)

    if a.model_by_case:
        os.environ["PLANNER_MODEL_BY_CASE"] = a.model_by_case
    run_id = a.run or f"{a.mode}-{a.model or llm.PLANNER_MODEL}"
    llm.set_run_id(run_id)
    run_dir = CODE_DIR / "runs" / run_id
    (run_dir / "plans").mkdir(parents=True, exist_ok=True)

    ds = Dataset()
    reqs = ds.load_requests(a.requests)
    if a.cases:
        keep = set(a.cases.split(","))
        reqs = [r for r in reqs if r["case_id"] in keep]

    if a.mode == "baseline":
        plans = run_baseline(ds, reqs)
    else:
        try:
            from agent.planner import run_planner
        except ImportError:
            print("The LLM planner (agent/planner.py) is not built yet; use --mode baseline.", file=sys.stderr)
            return 2
        plans = run_planner(ds, reqs, run_dir=run_dir, model=a.model, use_batch=a.batch)

    errors = 0
    for r in reqs:
        p = plans.get(r["case_id"])
        if p is None:
            continue
        (run_dir / "plans" / f"{r['case_id']}.json").write_text(json.dumps(p, indent=1, ensure_ascii=False), encoding="utf-8")
        errors += sum(1 for i in validate(ds, r, p) if i.severity == "error")
    out = run_dir / "output.csv"
    problems = write_output(plans, out, reqs)
    problems += check_file(out, reqs)
    print(f"run {run_id}: {len(plans)}/{len(reqs)} plans -> {out.relative_to(CODE_DIR.parent)}; "
          f"validator errors {errors}; file problems {len(problems)}")
    for p in problems[:10]:
        print("  ", p)
    if a.final:
        shutil.copyfile(out, CODE_DIR.parent / "output.csv")
        print("copied to output.csv at the repository root")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
