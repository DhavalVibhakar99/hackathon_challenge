"""Token and cost accounting from code/runs/usage.jsonl.

  python code/evaluation/usage.py --run <run_id> [--run <judge_run_id>] --requests N \
      --out code/evaluation/usage_report.md

Costs use agent/llm.py PRICES (USD per million tokens) with the 50% batch discount on
batch requests; cache hits replayed from the local disk cache cost nothing and are listed
separately."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from agent import llm  # noqa: E402

TOKEN_KEYS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def load(run_ids: list[str], usage_log: Path | None = None) -> list[dict]:
    p = Path(usage_log or llm.USAGE_LOG)
    if not p.exists():
        return []
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [r for r in rows if r.get("run_id") in set(run_ids)]


def summarize(rows: list[dict]) -> dict:
    """Per model and total: calls, tokens, cost. Disk-cache replays are counted apart."""
    per = defaultdict(lambda: {"calls": 0, "replayed": 0, "batch_calls": 0, "cost_usd": 0.0, **{k: 0 for k in TOKEN_KEYS}})
    for r in rows:
        m = per[r["model"]]
        if r.get("cached"):
            m["replayed"] += 1
            continue
        m["calls"] += 1
        m["batch_calls"] += bool(r.get("batch"))
        for k in TOKEN_KEYS:
            m[k] += r.get(k) or 0
        m["cost_usd"] += r.get("cost_usd") or 0.0
    total = {"calls": 0, "replayed": 0, "batch_calls": 0, "cost_usd": 0.0, **{k: 0 for k in TOKEN_KEYS}}
    for m in per.values():
        for k in total:
            total[k] += m[k]
    return {"per_model": dict(per), "total": total}


def tokens_of(m: dict) -> int:
    return sum(m[k] for k in TOKEN_KEYS)


def write_report(run_ids: list[str], n_requests: int, out: Path, title: str = "Token usage and cost"):
    s = summarize(load(run_ids))
    t = s["total"]
    lines = [f"# {title}", "", f"Runs: {', '.join(run_ids)}. Requests in the run: {n_requests}.", "",
             "Provider: Anthropic (Messages API and Message Batches API).", "",
             "| Model | Calls | Batch calls | Input | Output | Cache read | Cache write | Total tokens | Cost (USD) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for model, m in sorted(s["per_model"].items()):
        lines.append(f"| {model} | {m['calls']} | {m['batch_calls']} | {m['input_tokens']:,} | {m['output_tokens']:,} | "
                     f"{m['cache_read_input_tokens']:,} | {m['cache_creation_input_tokens']:,} | {tokens_of(m):,} | {m['cost_usd']:.4f} |")
    lines.append(f"| **All models** | {t['calls']} | {t['batch_calls']} | {t['input_tokens']:,} | {t['output_tokens']:,} | "
                 f"{t['cache_read_input_tokens']:,} | {t['cache_creation_input_tokens']:,} | {tokens_of(t):,} | {t['cost_usd']:.4f} |")
    n = max(n_requests, 1)
    lines += ["", f"- Average tokens per request: {tokens_of(t) / n:,.0f}",
              f"- Estimated total cost: ${t['cost_usd']:.4f}; per request: ${t['cost_usd'] / n:.5f}",
              f"- Responses replayed from the local cache (no charge): {t['replayed']}", "",
              "Prices (USD per million tokens: input, output, cache read, cache write): "
              + "; ".join(f"{k} {v[0]}/{v[1]}/{v[2]}/{v[3]}" for k, v in llm.PRICES.items())
              + f". Batch requests are billed at {int(llm.BATCH_DISCOUNT * 100)}%."]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description="usage report")
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--requests", type=int, required=True)
    ap.add_argument("--out", default=str(CODE_DIR / "evaluation" / "usage_report.md"))
    a = ap.parse_args(argv)
    s = write_report(a.run, a.requests, Path(a.out))
    print(json.dumps(s["total"]))


if __name__ == "__main__":
    main()
