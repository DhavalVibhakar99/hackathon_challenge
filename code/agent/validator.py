"""Deterministic plan validator.

``validate(ds, req, plan)`` returns a list of ``Issue`` records. ``error`` issues break a hard
rule (schema, budget, scope eligibility, scope or ad caps, citing records that did not exist
at ``as_of``); ``warn`` issues are suspicious but can be right (funding a pair whose secondary
metric is not confirmed passing, a metric value that differs from the engine).

``repair(ds, req, plan)`` applies the safe mechanical fixes: rounds amounts, drops zero
allocations, recomputes ``unallocated_budget_usd`` from the allocations, and fills
``fits_budget`` from the test estimate when both numbers are present.

A plan is a dict with the output columns: allocations, unallocated_budget_usd,
decision_metrics, creative_recommendations, comparisons, evidence_refs, rationale
(the ``_json`` suffix is optional)."""
from __future__ import annotations

import operator as _op
from dataclasses import dataclass

from .allocator import active_ad_limit
from .context import allowed_source_ids, known_source_ids
from .data import Dataset
from .metrics import pair_metrics
from .plan_builder import primary_block

OPS = {"<=": _op.le, ">=": _op.ge, "<": _op.lt, ">": _op.gt}
STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}
COLUMNS = ["allocations", "decision_metrics", "creative_recommendations", "comparisons", "evidence_refs"]
EPS = 0.005


@dataclass
class Issue:
    severity: str      # error | warn
    check: str         # short check name
    message: str

    def __str__(self):
        return f"[{self.severity}] {self.check}: {self.message}"


def col(plan: dict, name: str):
    return plan.get(name, plan.get(f"{name}_json"))


def _num(x):
    try:
        return None if x is None or isinstance(x, bool) else float(x)
    except (TypeError, ValueError):
        return None


def _scope_id(item: dict):
    s = item.get("scope")
    return s.get("scope_id") if isinstance(s, dict) else s


# --------------------------------------------------------------------------- checks
def check_schema(plan: dict) -> list[Issue]:
    out = []
    for c in COLUMNS:
        v = col(plan, c)
        if not isinstance(v, list):
            out.append(Issue("error", "schema", f"{c} must be a JSON array, got {type(v).__name__}"))
        elif any(not isinstance(x, dict) for x in v):
            out.append(Issue("error", "schema", f"{c} must contain only objects"))
    if _num(col(plan, "unallocated_budget_usd")) is None:
        out.append(Issue("error", "schema", "unallocated_budget_usd must be a number"))
    if not str(plan.get("rationale") or "").strip():
        out.append(Issue("error", "schema", "rationale is empty"))
    for a in col(plan, "allocations") or []:
        if not a.get("ad_variant_id") or not _scope_id(a) or _num(a.get("allocation_usd")) is None:
            out.append(Issue("error", "schema", f"allocation needs ad_variant_id, scope.scope_id, allocation_usd: {a}"))
    for m in col(plan, "decision_metrics") or []:
        for side in ("primary", "secondary"):
            s = m.get(side)
            if not isinstance(s, dict):
                out.append(Issue("error", "schema", f"decision_metrics {m.get('ad_variant_id')} lacks {side}"))
                continue
            for k in ("name", "unit", "status"):
                if k not in s:
                    out.append(Issue("error", "schema", f"{side} metric lacks {k}"))
            if "value" not in s:
                out.append(Issue("error", "schema", f"{side} metric lacks value (use null)"))
            if s.get("status") not in STATUSES:
                out.append(Issue("error", "schema", f"{side} status {s.get('status')!r} not in {sorted(STATUSES)}"))
        sec = m.get("secondary") or {}
        for k in ("operator", "limit", "meets_limit"):
            if k not in sec:
                out.append(Issue("error", "schema", f"secondary metric lacks {k}"))
    for c in col(plan, "comparisons") or []:
        if c.get("status") not in ("analyzed", "proposed"):
            out.append(Issue("error", "schema", f"comparison status {c.get('status')!r} must be analyzed|proposed"))
        for k in ("arms", "varied", "held_fixed"):
            v = c.get(k)
            if not isinstance(v, list) or any(not isinstance(x, str) for x in v):
                out.append(Issue("error", "schema", f"comparison {k} must be a list of strings"))
        if c.get("status") == "proposed":
            if c.get("comparison_id") is not None:
                out.append(Issue("error", "schema", "proposed comparison must have comparison_id null"))
            if not c.get("decision_rule"):
                out.append(Issue("warn", "schema", "proposed comparison has no decision_rule"))
        if c.get("status") == "analyzed" and not c.get("finding"):
            out.append(Issue("warn", "schema", f"analyzed comparison {c.get('comparison_id')} has no finding"))
    for e in col(plan, "evidence_refs") or []:
        if not e.get("source_id") or not e.get("detail"):
            out.append(Issue("error", "schema", f"evidence ref needs source_id and detail: {e}"))
    for r in col(plan, "creative_recommendations") or []:
        if "ad_variant_id" not in r or not r.get("element") or not r.get("proposed_change"):
            out.append(Issue("error", "schema", "creative recommendation needs ad_variant_id (or null), element, proposed_change"))
    return out


def check_budget_and_caps(ds: Dataset, req: dict, plan: dict) -> list[Issue]:
    out = []
    as_of = req["as_of"]
    budget = float(req["budget_usd"])
    scopes = {s["scope_id"]: s for s in ds.case_scopes(req["case_id"])}
    campaign_ads = {a["ad_id"] for a in ds.campaign_ads(req["campaign_id"])}
    allocs = col(plan, "allocations") or []
    total, per_scope, per_pair = 0.0, {}, {}
    for a in allocs:
        ad, sid, amt = a.get("ad_variant_id"), _scope_id(a), _num(a.get("allocation_usd"))
        if amt is None:
            continue
        if amt <= 0:
            out.append(Issue("error", "allocation", f"{ad}@{sid} has non-positive amount {amt}"))
        total += amt
        per_scope[sid] = per_scope.get(sid, 0.0) + amt
        per_pair[(sid, ad)] = per_pair.get((sid, ad), 0.0) + amt
        if ad not in ds.ads:
            out.append(Issue("error", "allocation", f"unknown ad {ad}"))
        elif ad not in campaign_ads:
            out.append(Issue("error", "allocation", f"{ad} is not a {req['campaign_id']} ad (source {ds.ads[ad]['ad_source']})"))
        if sid not in scopes:
            out.append(Issue("error", "eligibility", f"{sid} is not a scope of {req['case_id']}"))
        elif not scopes[sid]["eligible"]:
            out.append(Issue("error", "eligibility", f"{sid} is not eligible"))
    if total > budget + EPS:
        out.append(Issue("error", "budget", f"allocations total {total:.2f} exceed budget {budget:.2f}"))
    un = _num(col(plan, "unallocated_budget_usd"))
    if un is not None and abs(un - (budget - total)) > 0.01:
        out.append(Issue("error", "budget", f"unallocated {un} != budget {budget} - allocations {total:.2f}"))
    for sid, amt in per_scope.items():
        cap = scopes.get(sid, {}).get("max_spend_usd")
        if cap is not None and amt > float(cap) + EPS:
            out.append(Issue("error", "scope_cap", f"{sid} gets {amt:.2f} over its cap {cap}"))
    for (sid, ad), amt in per_pair.items():
        lim = active_ad_limit(ds, sid, ad, as_of)
        if lim and lim["max_spend_usd"] is not None and amt > float(lim["max_spend_usd"]) + EPS:
            out.append(Issue("error", "ad_cap", f"{ad}@{sid} gets {amt:.2f} over {lim['limit_id']} cap {lim['max_spend_usd']}"))
    return out


def check_evidence_refs(ds: Dataset, req: dict, plan: dict, allowed: set | None = None,
                        known: set | None = None) -> list[Issue]:
    out = []
    allowed = allowed if allowed is not None else allowed_source_ids(ds, req)
    known = known if known is not None else known_source_ids(ds)
    cited = []
    for e in col(plan, "evidence_refs") or []:
        cited.append(e.get("source_id"))
    for r in col(plan, "creative_recommendations") or []:
        if r.get("source_id"):
            cited.append(r["source_id"])
    for c in col(plan, "comparisons") or []:
        if c.get("comparison_id"):
            cited.append(c["comparison_id"])
            if c.get("status") == "analyzed":
                cited += [a for a in c.get("arms") or [] if isinstance(a, str) and a.startswith("arm_")]
    for sid in cited:
        if not sid:
            continue
        if sid not in known:
            out.append(Issue("error", "evidence_ref", f"{sid} does not exist in the dataset"))
        elif sid not in allowed:
            out.append(Issue("error", "as_of_leak", f"{sid} was not available at as_of {req['as_of']}"))
    # analyzed comparisons must exist and be visible; arms must belong to them
    for c in col(plan, "comparisons") or []:
        if c.get("status") == "analyzed" and c.get("comparison_id"):
            rows = ds.ab_by_id.get(c["comparison_id"], [])
            arm_ids = {r["arm_id"] for r in rows}
            bad = [a for a in c.get("arms") or [] if a.startswith("arm_") and a not in arm_ids]
            if bad:
                out.append(Issue("error", "comparison", f"{c['comparison_id']} has no arms {bad}"))
    return out


def check_decision_metrics(ds: Dataset, req: dict, plan: dict, pairs=None) -> list[Issue]:
    out = []
    op_s, lim = req["secondary_operator"], float(req["secondary_limit_pct"])
    pairs = pairs if pairs is not None else pair_metrics(ds, req)
    by_pair = {(p.scope_id, p.ad_id): p for p in pairs}
    for m in col(plan, "decision_metrics") or []:
        ad, sid = m.get("ad_variant_id"), _scope_id(m)
        sec = m.get("secondary") or {}
        prim = m.get("primary") or {}
        if sec.get("name") and sec["name"] != req["secondary_metric"]:
            out.append(Issue("warn", "metric", f"{ad}@{sid} secondary name {sec['name']} != {req['secondary_metric']}"))
        if sec.get("operator") and sec["operator"] != op_s:
            out.append(Issue("error", "metric", f"{ad}@{sid} secondary operator {sec['operator']} != {op_s}"))
        if _num(sec.get("limit")) is not None and abs(_num(sec["limit"]) - lim) > 1e-6:
            out.append(Issue("error", "metric", f"{ad}@{sid} secondary limit {sec['limit']} != {lim}"))
        v = _num(sec.get("value"))
        if sec.get("status") == "confirmed" and v is not None and sec.get("meets_limit") is not None:
            if bool(OPS.get(op_s, _op.le)(v, lim)) != bool(sec["meets_limit"]):
                out.append(Issue("error", "metric", f"{ad}@{sid} meets_limit={sec['meets_limit']} but {v} {op_s} {lim} is not that"))
        if sec.get("status") in ("pending", "unavailable") and sec.get("meets_limit") is not None:
            out.append(Issue("error", "metric", f"{ad}@{sid} secondary is {sec['status']} but meets_limit is set"))
        p = by_pair.get((sid, ad))
        if p is None:
            continue  # metric for a reference/peer pair; not checked against the case engine
        if p.sec_status == "confirmed" and sec.get("status") == "confirmed" and v is not None \
                and p.sec_value_pct is not None and abs(v - p.sec_value_pct) > 0.06:
            out.append(Issue("warn", "metric_value", f"{ad}@{sid} secondary {v} vs engine {p.sec_value_pct}"))
        if p.sec_status != sec.get("status") and sec.get("status") in STATUSES:
            out.append(Issue("warn", "metric_status", f"{ad}@{sid} secondary status {sec.get('status')} vs engine {p.sec_status}"))
        want = primary_block(req, p)["status"]
        if prim.get("status") in STATUSES and prim.get("status") != want and not (
                want == "unavailable" and prim.get("value") is None):
            out.append(Issue("warn", "metric_status", f"{ad}@{sid} primary status {prim.get('status')} vs engine {want}"))
        pv, ev = _num(prim.get("value")), _num(primary_block(req, p)["value"])
        if prim.get("status") == "confirmed" and pv is not None and ev is not None and abs(pv - ev) > 0.06 \
                and prim.get("name") == primary_block(req, p)["name"]:
            out.append(Issue("warn", "metric_value", f"{ad}@{sid} primary {pv} vs engine {ev}"))
    return out


def check_funded_pairs(ds: Dataset, req: dict, plan: dict, pairs=None) -> list[Issue]:
    """Funding should rest on confirmed primary and confirmed passing secondary evidence."""
    out = []
    pairs = pairs if pairs is not None else pair_metrics(ds, req)
    by_pair = {(p.scope_id, p.ad_id): p for p in pairs}
    for a in col(plan, "allocations") or []:
        ad, sid = a.get("ad_variant_id"), _scope_id(a)
        p = by_pair.get((sid, ad))
        if p is None:
            out.append(Issue("warn", "funded_evidence", f"{ad}@{sid} has no delivery evidence in this scope by as_of"))
            continue
        if p.outcome_status != "confirmed":
            out.append(Issue("warn", "funded_evidence", f"{ad}@{sid} funded with primary {p.outcome_status}"))
        if p.sec_status != "confirmed":
            out.append(Issue("warn", "funded_evidence", f"{ad}@{sid} funded with secondary {p.sec_status}"))
        elif p.meets_limit is False:
            out.append(Issue("error", "secondary_limit", f"{ad}@{sid} funded but fails the secondary limit ({p.sec_value_pct}%)"))
    return out


def check_test_costs(req: dict, plan: dict) -> list[Issue]:
    out = []
    budget = float(req["budget_usd"])
    total = sum(_num(a.get("allocation_usd")) or 0 for a in col(plan, "allocations") or [])
    for c in col(plan, "comparisons") or []:
        est, avail = _num(c.get("estimated_cost_usd")), _num(c.get("available_for_test_usd"))
        if est is not None and avail is None:
            out.append(Issue("warn", "test_cost", "estimated_cost_usd given without available_for_test_usd"))
        if avail is not None and avail > budget - total + EPS:
            out.append(Issue("warn", "test_cost", f"available_for_test_usd {avail} exceeds budget left after rollout {budget - total:.2f}"))
        if est is not None and avail is not None and "fits_budget" in c and c["fits_budget"] is not None:
            if bool(c["fits_budget"]) != (est <= avail + EPS):
                out.append(Issue("error", "test_cost", f"fits_budget={c['fits_budget']} but cost {est} vs available {avail}"))
    return out


def validate(ds: Dataset, req: dict, plan: dict, pairs=None, allowed=None, known=None) -> list[Issue]:
    issues = check_schema(plan)
    if any(i.severity == "error" and "must be a JSON array" in i.message for i in issues):
        return issues
    pairs = pairs if pairs is not None else pair_metrics(ds, req)
    issues += check_budget_and_caps(ds, req, plan)
    issues += check_evidence_refs(ds, req, plan, allowed, known)
    issues += check_decision_metrics(ds, req, plan, pairs)
    issues += check_funded_pairs(ds, req, plan, pairs)
    issues += check_test_costs(req, plan)
    return issues


# --------------------------------------------------------------------------- repair
def _round(x: float):
    r = round(float(x), 2)
    return int(r) if r == int(r) else r


def repair(ds: Dataset, req: dict, plan: dict) -> dict:
    """Mechanical fixes only; never changes which ads are funded or how much."""
    plan = dict(plan)
    allocs = []
    for a in col(plan, "allocations") or []:
        amt = _num(a.get("allocation_usd"))
        if amt is None or amt <= 0:
            continue
        sid = _scope_id(a)
        allocs.append({**a, "scope": {"scope_id": sid}, "allocation_usd": _round(amt)})
    plan["allocations"] = allocs
    plan.pop("allocations_json", None)
    total = sum(a["allocation_usd"] for a in allocs)
    plan["unallocated_budget_usd"] = _round(float(req["budget_usd"]) - total)
    plan.pop("unallocated_budget_usd_json", None)
    comps = []
    for c in col(plan, "comparisons") or []:
        c = dict(c)
        est, avail = _num(c.get("estimated_cost_usd")), _num(c.get("available_for_test_usd"))
        if est is not None and avail is not None:
            c["fits_budget"] = est <= avail + EPS
        comps.append(c)
    plan["comparisons"] = comps
    plan.pop("comparisons_json", None)
    for c in ("decision_metrics", "creative_recommendations", "evidence_refs"):
        plan[c] = col(plan, c) or []
        plan.pop(f"{c}_json", None)
    return plan
