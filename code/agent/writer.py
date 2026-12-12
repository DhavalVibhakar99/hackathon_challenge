"""Writes plans to ``output.csv`` in the published column order (header taken from
``dataset/output.csv``), LF line endings, compact JSON cells, and checks case coverage."""
from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path

from .data import DATASET_DIR

JSON_COLUMNS = ["allocations_json", "decision_metrics_json", "creative_recommendations_json",
                "comparisons_json", "evidence_refs_json"]


def header(dataset_dir: Path | None = None) -> list[str]:
    p = Path(dataset_dir or DATASET_DIR) / "output.csv"
    with open(p, encoding="utf-8", newline="") as f:
        return next(csv.reader(f))


def _num_cell(x) -> str:
    x = round(float(x), 2)
    return str(int(x)) if x == int(x) else f"{x:.2f}".rstrip("0")


def _json_cell(v) -> str:
    return json.dumps(v if v is not None else [], ensure_ascii=False, separators=(",", ":"))


def plan_to_row(case_id: str, plan: dict) -> dict:
    def get(name):
        return plan.get(name, plan.get(name.removesuffix("_json")))
    row = {"case_id": case_id}
    for c in JSON_COLUMNS:
        v = get(c)
        row[c] = v if isinstance(v, str) else _json_cell(v)
    row["unallocated_budget_usd"] = _num_cell(get("unallocated_budget_usd"))
    row["rationale"] = " ".join(str(get("rationale") or "").split())
    return row


def write_output(plans: dict[str, dict], path: Path | str, requests: list[dict] | None = None,
                 dataset_dir: Path | None = None) -> list[str]:
    """Write ``{case_id: plan}`` in request order. Returns a list of coverage problems
    (missing or extra case IDs); the file is still written so partial runs can be inspected."""
    cols = header(dataset_dir)
    order = [r["case_id"] for r in requests] if requests else sorted(plans, key=lambda c: int(c.split("_")[1]))
    problems = [f"missing plan for {c}" for c in order if c not in plans]
    problems += [f"plan for unknown case {c}" for c in plans if requests and c not in set(order)]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    w.writeheader()
    for c in order:
        if c in plans:
            w.writerow(plan_to_row(c, plans[c]))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(buf.getvalue(), encoding="utf-8")
    os.replace(tmp, path)
    return problems


def read_output(path: Path | str) -> dict[str, dict]:
    """Parse an output.csv back into ``{case_id: plan}`` with JSON columns decoded."""
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            plan = {}
            for k, v in r.items():
                if k in JSON_COLUMNS:
                    try:
                        plan[k] = json.loads(v) if v else []
                    except json.JSONDecodeError:
                        plan[k] = v      # keep raw text; the validator reports the schema error
                else:
                    plan[k] = v
            out[r["case_id"]] = plan
    return out


def check_file(path: Path | str, requests: list[dict], dataset_dir: Path | None = None) -> list[str]:
    """Header, coverage, one row per case, parseable JSON arrays."""
    problems = []
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != header(dataset_dir):
        problems.append("header does not match dataset/output.csv")
    ids = [r[0] for r in rows[1:]]
    want = [r["case_id"] for r in requests]
    if sorted(ids) != sorted(want):
        problems.append(f"case coverage differs: missing {sorted(set(want) - set(ids))[:5]}, extra {sorted(set(ids) - set(want))[:5]}")
    if len(ids) != len(set(ids)):
        problems.append("duplicate case rows")
    for c, plan in read_output(path).items():
        for k in JSON_COLUMNS:
            if not isinstance(plan.get(k), list):
                problems.append(f"{c}: {k} is not a JSON array")
    return problems
