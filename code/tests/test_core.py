"""Offline tests (no API calls): engine vs worked samples, validator catches broken plans,
writer round-trip, per-case model selection, batch submission/collection with a fake client.

  .venv/bin/python -m unittest discover -s code/tests -v
"""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
DATA = CODE_DIR.parent / "dataset"

from agent import llm  # noqa: E402
from agent.allocator import allocate  # noqa: E402
from agent.data import Dataset  # noqa: E402
from agent.metrics import pair_metrics  # noqa: E402
from agent.plan_builder import baseline_plan  # noqa: E402
from agent.validator import repair, validate  # noqa: E402
from agent.writer import check_file, read_output, write_output  # noqa: E402

DS = Dataset()
REQS = {r["case_id"]: r for r in csv.DictReader(open(DATA / "sample_marketing_requests.csv", encoding="utf-8"))}
GOLD = {r["case_id"]: r for r in csv.DictReader(open(DATA / "sample_output.csv", encoding="utf-8"))}


def gold_plan(cid):
    return {k: (json.loads(v) if k.endswith("_json") else v) for k, v in GOLD[cid].items()}


def errors(req, plan):
    return [i for i in validate(DS, req, plan) if i.severity == "error"]


class EngineTests(unittest.TestCase):
    def test_reproduces_sample_allocations(self):
        for cid, g in GOLD.items():
            r = REQS[cid]
            res = allocate(DS, r, pair_metrics(DS, r))
            got = sorted((a.ad_id, a.scope_id, a.amount) for a in res.allocations)
            exp = sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
                         for a in json.loads(g["allocations_json"]))
            self.assertEqual(got, exp, cid)


def _find_fixtures():
    """Pick test cases by property from the data, so no dataset ID is written in the tests."""
    from agent.allocator import active_ad_limit
    fx = {}
    for cid, r in REQS.items():
        scopes = {s["scope_id"]: s for s in DS.case_scopes(cid)}
        for p in pair_metrics(DS, r):
            eligible = scopes[p.scope_id]["eligible"]
            lim = active_ad_limit(DS, p.scope_id, p.ad_id, r["as_of"])
            cap = min(float(scopes[p.scope_id]["max_spend_usd"] or 0), float(r["budget_usd"]))
            if eligible and lim and lim["max_spend_usd"] and lim["max_spend_usd"] + 5 <= cap and "ad_cap" not in fx:
                fx["ad_cap"] = (cid, p.scope_id, p.ad_id, float(lim["max_spend_usd"]))
            if eligible and p.sec_status == "confirmed" and p.meets_limit is False and "sec_fail" not in fx:
                fx["sec_fail"] = (cid, p.scope_id, p.ad_id)
        g = gold_plan(cid)
        if "fits_budget" not in fx and any("fits_budget" in c for c in g["comparisons_json"]):
            fx["fits_budget"] = cid
        if "meets" not in fx and any(m["secondary"]["status"] == "confirmed" for m in g["decision_metrics_json"]):
            fx["meets"] = cid
        if "funded" not in fx and g["allocations_json"]:
            fx["funded"] = cid
    return fx


FX = _find_fixtures()
FAKE_REPORT_ID = "outcome-report_" + "9" * 7   # an ID shape that does not exist in the dataset


class ValidatorTests(unittest.TestCase):
    def test_fixtures_found(self):
        for k in ("ad_cap", "sec_fail", "fits_budget", "meets", "funded"):
            self.assertIn(k, FX)

    def test_worked_plans_have_no_errors(self):
        for cid in GOLD:
            self.assertEqual(errors(REQS[cid], gold_plan(cid)), [], cid)

    def test_catches_over_budget(self):
        cid = FX["funded"]
        p = gold_plan(cid)
        p["allocations_json"][0]["allocation_usd"] += float(REQS[cid]["budget_usd"]) + 1
        self.assertTrue(any(i.check in ("budget", "scope_cap", "ad_cap") for i in errors(REQS[cid], p)))

    def test_catches_unreconciled_unallocated(self):
        cid = FX["funded"]
        p = gold_plan(cid)
        p["unallocated_budget_usd"] = str(float(p["unallocated_budget_usd"]) + 7)
        self.assertTrue(any(i.check == "budget" for i in errors(REQS[cid], p)))

    def _single(self, cid, sid, ad, amt):
        p = gold_plan(cid)
        p["allocations_json"] = [{"ad_variant_id": ad, "scope": {"scope_id": sid}, "allocation_usd": amt}]
        p["unallocated_budget_usd"] = str(float(REQS[cid]["budget_usd"]) - amt)
        return p

    def test_catches_ad_cap(self):
        cid, sid, ad, cap = FX["ad_cap"]
        self.assertTrue(any(i.check == "ad_cap" for i in errors(REQS[cid], self._single(cid, sid, ad, cap + 5))))

    def test_catches_secondary_limit_failure(self):
        cid, sid, ad = FX["sec_fail"]
        self.assertTrue(any(i.check == "secondary_limit" for i in errors(REQS[cid], self._single(cid, sid, ad, 1))))

    def test_catches_foreign_scope_and_peer_ad(self):
        cid = FX["funded"]
        other = next(s for s in DS.scopes.values() if s["case_id"] not in (None, cid))
        peer_ad = next(a for a in DS.ads.values() if a["ad_source"] != "campaign")
        checks = {i.check for i in errors(REQS[cid], self._single(cid, other["scope_id"], peer_ad["ad_id"], 1))}
        self.assertIn("eligibility", checks)
        self.assertIn("allocation", checks)

    def test_catches_as_of_leak_and_made_up_ids(self):
        cid = FX["funded"]
        r = REQS[cid]
        future = next(o for o in DS.outcomes if o["reported_on"] > r["as_of"])
        p = gold_plan(cid)
        p["evidence_refs_json"] += [{"source_id": future["report_id"], "detail": "x"},
                                    {"source_id": FAKE_REPORT_ID, "detail": "y"}]
        checks = {i.check for i in errors(r, p)}
        self.assertIn("as_of_leak", checks)
        self.assertIn("evidence_ref", checks)

    def test_catches_wrong_meets_limit_and_fits_budget(self):
        cid = FX["meets"]
        p = gold_plan(cid)
        m = next(m for m in p["decision_metrics_json"] if m["secondary"]["status"] == "confirmed")
        m["secondary"]["meets_limit"] = not m["secondary"]["meets_limit"]
        self.assertTrue(any(i.check == "metric" for i in errors(REQS[cid], p)))
        cid = FX["fits_budget"]
        p = gold_plan(cid)
        c = next(c for c in p["comparisons_json"] if "fits_budget" in c)
        c["fits_budget"] = not c["fits_budget"]
        self.assertTrue(any(i.check == "test_cost" for i in errors(REQS[cid], p)))

    def test_repair_reconciles(self):
        cid = FX["funded"]
        p = gold_plan(cid)
        p["unallocated_budget_usd"] = "0"
        p = repair(DS, REQS[cid], p)
        self.assertEqual(errors(REQS[cid], p), [])


class WriterTests(unittest.TestCase):
    def test_round_trip(self):
        plans = {cid: repair(DS, REQS[cid], baseline_plan(DS, REQS[cid])) for cid in list(REQS)[:5]}
        reqs = [REQS[c] for c in plans]
        first = reqs[0]["case_id"]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "output.csv"
            self.assertEqual(write_output(plans, out, reqs), [])
            self.assertEqual(check_file(out, reqs), [])
            back = read_output(out)
            self.assertEqual(back[first]["allocations_json"], plans[first]["allocations"])
            self.assertNotIn(b"\r\n", out.read_bytes())


class LlmConfigTests(unittest.TestCase):
    def setUp(self):
        self.env = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.env)

    def test_model_per_case(self):
        a, b = list(REQS)[:2]
        os.environ["PLANNER_MODEL_BY_CASE"] = json.dumps({a: "claude-opus-5-5"})
        self.assertEqual(llm.planner_model(a), "claude-opus-5-5")
        self.assertEqual(llm.planner_model(b), llm.PLANNER_MODEL)
        self.assertEqual(llm.planner_model(a, override="claude-haiku-5-5"), "claude-haiku-5-5")

    def test_params_have_no_sampling_fields(self):
        p = llm.build_params([{"role": "user", "content": "hi"}], model="claude-haiku-5-5", effort="low")
        self.assertNotIn("temperature", p)
        self.assertEqual(p["output_config"], {"effort": "low"})

    def test_batch_with_fake_client(self):
        calls = {}

        def msg(text, cid):
            return types.SimpleNamespace(model_dump=lambda **_: {
                "id": "msg_" + cid, "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 100, "output_tokens": 10}})

        class FakeBatches:
            def create(self, requests):
                calls["requests"] = list(requests)
                return types.SimpleNamespace(id="msgbatch_test", processing_status="in_progress")

            def retrieve(self, bid):
                calls["polls"] = calls.get("polls", 0) + 1
                return types.SimpleNamespace(id=bid, processing_status="ended" if calls["polls"] > 1 else "in_progress")

            def results(self, bid):
                for r in reversed(calls["requests"]):   # any order
                    cid = r["custom_id"]
                    if cid == "bad":
                        yield types.SimpleNamespace(custom_id=cid, result=types.SimpleNamespace(type="errored", error="boom"))
                    else:
                        yield types.SimpleNamespace(custom_id=cid, result=types.SimpleNamespace(
                            type="succeeded", message=msg("answer " + cid, cid)))

        fake = types.SimpleNamespace(messages=types.SimpleNamespace(batches=FakeBatches()))
        with tempfile.TemporaryDirectory() as d:
            old = (llm.CACHE_DIR, llm.USAGE_LOG, llm.BATCH_DIR, llm._client, llm.LLM_BACKEND)
            llm.CACHE_DIR, llm.USAGE_LOG, llm.BATCH_DIR = Path(d) / "c", Path(d) / "u.jsonl", Path(d) / "b"
            llm._client, llm.LLM_BACKEND = fake, "api"
            try:
                items = [llm.BatchItem(c, llm.build_params([{"role": "user", "content": c}], model="claude-haiku-5-5"),
                                       tag="t", case_id=c) for c in ("req-a", "req-b", "bad")]
                res = llm.batch_call(items, poll_seconds=0)
                self.assertEqual(llm.text_of(res["req-a"]), "answer req-a")
                self.assertEqual(res["bad"]["error"], "errored")
                self.assertEqual(len(calls["requests"]), 3)
                # second call: the two successes come from cache, only the failure is resent
                res2 = llm.batch_call(items, poll_seconds=0)
                self.assertEqual(len(calls["requests"]), 1)
                self.assertEqual(llm.text_of(res2["req-b"]), "answer req-b")
                usage = [json.loads(x) for x in llm.USAGE_LOG.read_text().splitlines()]
                live = [u for u in usage if not u["cached"]]
                self.assertTrue(all(u["batch"] for u in live))
                self.assertAlmostEqual(live[0]["cost_usd"], (100 * 0.10 + 10 * 0.50) / 1e6 * 0.5)
                # cache-only backend refuses live calls
                llm._client, llm.LLM_BACKEND = None, "cache"
                with self.assertRaises(RuntimeError):
                    llm.call([{"role": "user", "content": "never sent"}], model="claude-haiku-5-5")
            finally:
                llm.CACHE_DIR, llm.USAGE_LOG, llm.BATCH_DIR, llm._client, llm.LLM_BACKEND = old


if __name__ == "__main__":
    unittest.main()
