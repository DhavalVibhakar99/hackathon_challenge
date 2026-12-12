"""Builds the code-owned parts of a plan from the deterministic engine.

The planner (LLM) decides *what* to fund and writes the reasoning; numbers that can be
computed are filled here so they always match the records: decision metrics per
(scope, ad), evidence refs for the reports behind them, analyzed A/B arm results, and
a complete engine-only baseline plan used as a fallback and as the evaluator's reference."""
from __future__ import annotations

from .allocator import active_ad_limit, allocate
from .data import Dataset
from .metrics import PairMetrics, _num, pair_metrics, primary_for, r2


def _clean_num(x):
    if x is None:
        return None
    x = round(float(x), 2)
    return int(x) if x == int(x) else x


def primary_block(req: dict, p: PairMetrics, value_terms: dict | None = None) -> dict:
    obj = req["objective"]
    status = p.outcome_status
    outcomes = p.outcomes if status == "confirmed" else None
    if obj == "cost_per_outcome":
        val = r2(p.spend_usd / outcomes) if outcomes else None
        if outcomes == 0:
            status = "unavailable"   # zero denominator
        return {"name": "cost_per_outcome", "value": val, "unit": "USD", "status": status}
    if obj == "max_confirmed_outcomes":
        return {"name": "max_confirmed_outcomes", "value": outcomes, "unit": "count", "status": status}
    if obj == "net_value":
        unit_value = None
        if value_terms and p.ad_id in value_terms:
            unit_value = value_terms[p.ad_id]
        elif _num(req.get("outcome_value_usd")) is not None:
            unit_value = _num(req["outcome_value_usd"]) - (_num(req.get("incentive_cost_usd")) or 0.0)
        val = r2(outcomes * unit_value - p.spend_usd) if (outcomes is not None and unit_value is not None) else None
        if outcomes is not None and unit_value is None:
            status = "unavailable"
        return {"name": "net_value", "value": val, "unit": "USD", "status": status}
    name, val, unit, _ = primary_for(req, p.spend_usd, outcomes, value_terms, p.ad_id)
    return {"name": name, "value": val, "unit": unit, "status": status}


def secondary_block(req: dict, p: PairMetrics) -> dict:
    lim = float(req["secondary_limit_pct"])
    out = {"name": req["secondary_metric"], "value": p.sec_value_pct if p.sec_status == "confirmed" else None,
           "unit": "percent", "status": p.sec_status, "operator": req["secondary_operator"],
           "limit": _clean_num(lim), "meets_limit": p.meets_limit if p.sec_status == "confirmed" else None}
    if p.sec_status == "confirmed":
        out["numerator"], out["denominator"] = p.sec_num, p.sec_den
    return out


def decision_metric(req: dict, p: PairMetrics, value_terms: dict | None = None) -> dict:
    return {"ad_variant_id": p.ad_id, "scope": {"scope_id": p.scope_id},
            "spend_usd": _clean_num(p.spend_usd),
            "qualifying_outcomes": p.outcomes if p.outcome_status == "confirmed" else None,
            "primary": primary_block(req, p, value_terms), "secondary": secondary_block(req, p)}


def decision_metrics(ds: Dataset, req: dict, pairs: list[PairMetrics] | None = None,
                     only: set | None = None, value_terms: dict | None = None) -> list[dict]:
    """One entry per (scope, ad) in the case, or only those in ``only`` {(scope_id, ad_id)}."""
    pairs = pairs if pairs is not None else pair_metrics(ds, req, value_terms)
    return [decision_metric(req, p, value_terms) for p in pairs if only is None or (p.scope_id, p.ad_id) in only]


def pair_evidence_refs(ds: Dataset, req: dict, p: PairMetrics) -> list[dict]:
    refs = []
    for did in p.delivery_ids:
        d = ds.deliveries[did]
        refs.append({"source_id": did, "detail": f"{p.ad_id} in {p.scope_id} on {d['delivery_date']}: "
                                                 f"${_clean_num(d['spend_usd'])} spend, {d['impressions']} impressions, {d['clicks']} clicks."})
    for rid in p.outcome_report_ids:
        o = next(x for x in ds.outcomes if x["report_id"] == rid)
        what = f"{o['count']} {req['success_event']}" if o["count"] is not None else f"{req['success_event']} pending (settles {o['settles_on']})"
        refs.append({"source_id": rid, "detail": f"{p.ad_id} in {p.scope_id}: {what}."})
    for rid in p.sec_report_ids:
        s = next(x for x in ds.secondaries if x["report_id"] == rid)
        if s["numerator"] is None:
            what = f"{req['secondary_metric']} pending (settles {s['settles_on']})"
        else:
            what = f"{s['numerator']} of {s['denominator']} for {req['secondary_metric']}"
        refs.append({"source_id": rid, "detail": f"{p.ad_id} in {p.scope_id}: {what}."})
    lim = active_ad_limit(ds, p.scope_id, p.ad_id, req["as_of"])
    if lim:
        refs.append({"source_id": lim["limit_id"], "detail": f"{p.ad_id} in {p.scope_id} limited to "
                                                             f"${_clean_num(lim['max_spend_usd'])}: {lim['reason']}"})
    return refs


def analyzed_comparisons(ds: Dataset, req: dict, pairs: list[PairMetrics]) -> list[dict]:
    """Visible completed comparisons touching the case deliveries, with per-arm numbers."""
    as_of = req["as_of"]
    deliv = [d for p in pairs for d in p.delivery_ids]
    by_deliv = {d: p for p in pairs for d in p.delivery_ids}
    out = []
    for cid, rows in sorted(ds.ab_tests_for_deliveries(deliv, as_of).items()):
        if not all(r["visible"] for r in rows):
            continue
        arms, parts = [], []
        for r in sorted(rows, key=lambda r: r["arm_id"]):
            arms.append(r["arm_id"])
            p = by_deliv.get(r["delivery_id"])
            if p:
                pb, sb = primary_block(req, p), secondary_block(req, p)
                parts.append(f"{r['arm_id']} ({r['delivery_id']}, {p.ad_id}): {pb['name']} {pb['value']} ({pb['status']}), "
                             f"{sb['name']} {sb['value']}% ({sb['status']}, meets limit: {sb['meets_limit']}), "
                             f"spend ${_clean_num(p.spend_usd)}, outcomes {p.outcomes}")
        out.append({"status": "analyzed", "comparison_id": cid, "arms": arms,
                    "varied": [rows[0]["changed_element"]], "held_fixed": [rows[0]["held_fixed"]],
                    "finding": "; ".join(parts)})
    return out


def baseline_plan(ds: Dataset, req: dict, min_outcomes: int | None = None, excluded: set | None = None) -> dict:
    """Engine-only plan: no creative judgement, no reading of free-text limits."""
    pairs = pair_metrics(ds, req)
    res = allocate(ds, req, pairs, min_outcomes=min_outcomes, excluded=excluded)
    allocs = [{"ad_variant_id": a.ad_id, "scope": {"scope_id": a.scope_id}, "allocation_usd": _clean_num(a.amount)}
              for a in res.allocations]
    refs = [{"source_id": req["case_id"], "detail": f"${_clean_num(req['budget_usd'])} to allocate; "
                                                    f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%."}]
    for s in ds.case_scopes(req["case_id"]):
        refs.append({"source_id": s["scope_id"], "detail": f"{s['region']} {s['audience']} on {s['channel']}: "
                                                           f"eligible={bool(s['eligible'])}, cap ${_clean_num(s['max_spend_usd'])}."})
    for p in pairs:
        refs += pair_evidence_refs(ds, req, p)
    comps = analyzed_comparisons(ds, req, pairs)
    funded = ", ".join(f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']})" for a in allocs) or "nothing"
    rej = "; ".join(f"{p.ad_id} in {p.scope_id}: {why}" for p, why in res.rejected[:6])
    rationale = (f"Fund {funded}, ranked by {req['objective']} on confirmed results at {req['as_of']}, within scope and "
                 f"ad caps, keeping {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%. "
                 f"${_clean_num(res.unallocated)} stays unallocated." + (f" Not funded: {rej}." if rej else ""))
    return {"allocations": allocs, "unallocated_budget_usd": _clean_num(res.unallocated),
            "decision_metrics": decision_metrics(ds, req, pairs), "creative_recommendations": [],
            "comparisons": comps, "evidence_refs": refs, "rationale": rationale}
