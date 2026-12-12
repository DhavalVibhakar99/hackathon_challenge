"""Planner loop with a scripted fake model (no API): tools run, a bad citation is rejected
and fixed, code computes test cost and timing, and the trace records every step."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import llm, planner  # noqa: E402
from agent.data import Dataset  # noqa: E402
from agent.validator import validate  # noqa: E402
from fake_model import make_fake  # noqa: E402

DS = Dataset()
REQS = list(csv.DictReader(open(CODE_DIR.parent / "dataset" / "sample_marketing_requests.csv", encoding="utf-8")))


def _case_with_video():
    for r in REQS:
        ctx = planner.build_context(DS, r, with_media=False)
        if any((a.get("media_path") or "").endswith(".mp4") for a in ctx["ads"]):
            return r
    return REQS[0]


class PlannerOfflineTests(unittest.TestCase):
    def test_round_trip_with_fake_model(self):
        req = _case_with_video()
        orig = llm.call
        llm.call = make_fake()
        try:
            with tempfile.TemporaryDirectory() as d:
                plans = planner.run_planner(DS, [req], trace_dir=Path(d), log=lambda *a: None)
                t = json.loads((Path(d) / f"{req['case_id']}.json").read_text())
        finally:
            llm.call = orig
        plan = plans[req["case_id"]]
        self.assertIsNone(t["fallback"])
        kinds = [(s["kind"], s.get("name"), s.get("accepted")) for s in t["steps"]]
        self.assertIn(("tool", "run_allocator", None), kinds)
        self.assertIn(("tool", "inspect_media", None), kinds)
        self.assertIn(("submit", None, False), kinds)      # made-up citation rejected
        self.assertIn(("submit", None, True), kinds)       # fixed and accepted
        calc = next(s for s in t["steps"] if s.get("name") == "calc")
        self.assertTrue(str(calc["output"]["bad"]).startswith("error"))   # no code execution through calc
        test = next(c for c in plan["comparisons"] if c["status"] == "proposed")
        self.assertEqual(test["estimated_cost_usd"], 13)                 # 5 x 2 + 3, computed by code
        self.assertFalse(test["fits_deadline"])                          # 3 + 7 days past the needed-by date
        self.assertEqual(test["available_for_test_usd"], plan["unallocated_budget_usd"])
        self.assertEqual([i for i in validate(DS, req, plan) if i.severity == "error"], [])
        self.assertNotIn('"data"', json.dumps(t["messages"]))            # no image bytes in the trace

    def test_safe_eval(self):
        self.assertEqual(planner.safe_eval("round(180 - 55 - 110, 2)"), 15)
        for bad in ("__import__('os')", "open('x')", "2 ** 100000", "[].__class__"):
            with self.assertRaises(Exception):
                planner.safe_eval(bad)


if __name__ == "__main__":
    unittest.main()
