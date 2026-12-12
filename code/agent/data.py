"""Evidence store: loads the supplied CSV/SQLite/markdown files once and exposes
read-only retrieval helpers. Every helper that returns report rows takes an
``as_of`` cutoff and labels rows published after it as not visible, so callers
never use evidence from the future by accident."""
from __future__ import annotations

import csv
import os
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

DATASET_DIR = Path(os.environ.get("DATASET_DIR", Path(__file__).resolve().parents[2] / "dataset"))


def _rows(db: str, sql: str = None) -> list[dict]:
    con = sqlite3.connect(DATASET_DIR / f"{db}.sqlite")
    con.row_factory = sqlite3.Row
    table = db
    out = [dict(r) for r in con.execute(sql or f"select * from {table}")]
    con.close()
    return out


class Dataset:
    def __init__(self, dataset_dir: Path | str | None = None):
        global DATASET_DIR
        if dataset_dir:
            DATASET_DIR = Path(dataset_dir)
        self.dir = DATASET_DIR
        self.ads = {r["ad_id"]: r for r in _rows("ads")}
        self.scopes = {r["scope_id"]: r for r in _rows("case_scopes")}
        self.deliveries = {r["delivery_id"]: r for r in _rows("delivery_report")}
        self.outcomes = _rows("outcome_reports")
        self.secondaries = _rows("secondary_reports")
        self.ad_limits = _rows("ad_limits")
        self.ab_tests = _rows("ab_tests")
        self.segments = _rows("video_segment_metrics")
        self._index()
        self.briefs = self._load_briefs()

    # ------------------------------------------------------------------ indexes
    def _index(self):
        from collections import defaultdict
        self.scopes_by_case = defaultdict(list)
        for s in self.scopes.values():
            if s["case_id"]:
                self.scopes_by_case[s["case_id"]].append(s)
        self.deliv_by_scope = defaultdict(list)
        self.deliv_by_ad = defaultdict(list)
        for d in self.deliveries.values():
            self.deliv_by_scope[d["scope_id"]].append(d)
            self.deliv_by_ad[d["ad_id"]].append(d)
        self.out_by_deliv = defaultdict(list)
        for o in self.outcomes:
            self.out_by_deliv[o["delivery_id"]].append(o)
        self.sec_by_deliv = defaultdict(list)
        for o in self.secondaries:
            self.sec_by_deliv[o["delivery_id"]].append(o)
        self.seg_by_deliv = defaultdict(list)
        for o in self.segments:
            self.seg_by_deliv[o["delivery_id"]].append(o)
        self.ab_by_deliv = defaultdict(list)
        self.ab_by_id = defaultdict(list)
        for o in self.ab_tests:
            self.ab_by_deliv[o["delivery_id"]].append(o)
            self.ab_by_id[o["comparison_id"]].append(o)
        self.limits_by_scope = defaultdict(list)
        for o in self.ad_limits:
            self.limits_by_scope[o["scope_id"]].append(o)
        self.ads_by_campaign = defaultdict(list)
        for a in self.ads.values():
            self.ads_by_campaign[a["campaign_id"]].append(a)

    def _load_briefs(self) -> dict:
        briefs = {}
        for p in sorted((self.dir / "campaign_briefs").glob("*.md")):
            text = p.read_text(encoding="utf-8")
            m = re.search(r"campaign_\d+", text)
            if m:
                briefs[m.group(0)] = {"file": p.name, "text": text}
        return briefs

    # ------------------------------------------------------------------ requests
    @staticmethod
    def load_requests(path: Path | str) -> list[dict]:
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    # ------------------------------------------------------------------ tools
    def brief(self, campaign_id: str) -> str:
        b = self.briefs.get(campaign_id)
        return b["text"] if b else ""

    def case_scopes(self, case_id: str) -> list[dict]:
        return sorted(self.scopes_by_case.get(case_id, []), key=lambda s: s["scope_id"])

    def scope_deliveries(self, scope_id: str, as_of: str | None = None) -> list[dict]:
        ds = sorted(self.deliv_by_scope.get(scope_id, []), key=lambda d: (d["delivery_date"], d["delivery_id"]))
        if as_of:
            ds = [d for d in ds if d["delivery_date"] <= as_of]
        return ds

    def outcome_reports(self, delivery_id: str, as_of: str) -> list[dict]:
        rows = sorted(self.out_by_deliv.get(delivery_id, []), key=lambda r: (r["reported_on"], r["report_id"]))
        return [dict(r, visible=r["reported_on"] <= as_of) for r in rows]

    def secondary_reports(self, delivery_id: str, as_of: str) -> list[dict]:
        rows = sorted(self.sec_by_deliv.get(delivery_id, []), key=lambda r: (r["reported_on"], r["report_id"]))
        return [dict(r, visible=r["reported_on"] <= as_of) for r in rows]

    def video_segments(self, delivery_id: str, as_of: str) -> list[dict]:
        rows = sorted(self.seg_by_deliv.get(delivery_id, []), key=lambda r: r["segment_start_ms"])
        return [dict(r, visible=r["reported_on"] <= as_of) for r in rows]

    def scope_ad_limits(self, scope_id: str, as_of: str) -> list[dict]:
        rows = sorted(self.limits_by_scope.get(scope_id, []), key=lambda r: (r["reported_on"], r["limit_id"]))
        return [dict(r, visible=r["reported_on"] <= as_of) for r in rows]

    def ab_tests_for_deliveries(self, delivery_ids, as_of: str) -> dict:
        comps = {}
        for d in delivery_ids:
            for row in self.ab_by_deliv.get(d, []):
                comps[row["comparison_id"]] = None
        out = {}
        for cid in comps:
            rows = self.ab_by_id[cid]
            out[cid] = [dict(r, visible=r["reported_on"] <= as_of) for r in rows]
        return out

    def campaign_ads(self, campaign_id: str) -> list[dict]:
        return sorted(self.ads_by_campaign.get(campaign_id, []), key=lambda a: int(a["ad_id"].split("_")[1]))

    def media_abspath(self, ad_id: str) -> Path | None:
        a = self.ads.get(ad_id)
        if not a or not a["media_path"]:
            return None
        p = self.dir / a["media_path"]
        return p if p.exists() else None
