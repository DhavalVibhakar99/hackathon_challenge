"""Per-field agreement between a plan and the worked sample plan for the same case.

Used by the evaluator (agreement section) and by compare_models.py (per-field accuracy).
Every score is in [0, 1]; ``None`` means the field does not apply to this case."""
from __future__ import annotations

import json


def _scope_id(item):
    s = item.get("scope")
    return s.get("scope_id") if isinstance(s, dict) else (s or item.get("scope_id"))


def _col(plan, name):
    v = plan.get(name, plan.get(f"{name}_json"))
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            return v
    return v


def _f(x):
    try:
        return None if x is None or isinstance(x, bool) else round(float(x), 2)
    except (TypeError, ValueError):
        return None


def _close(a, b, tol=0.011):
    fa, fb = _f(a), _f(b)
    if fa is None or fb is None:
        return a == b
    return abs(fa - fb) <= tol


def _f1(mine: set, ref: set):
    if not mine and not ref:
        return 1.0
    tp = len(mine & ref)
    if tp == 0:
        return 0.0
    p, r = tp / len(mine), tp / len(ref)
    return round(2 * p * r / (p + r), 3)


FIELDS = ["allocations_exact", "funded_pairs_f1", "amounts_on_matched_pairs", "unallocated",
          "metric_values", "metric_statuses", "meets_limit", "analyzed_comparisons", "proposed_test",
          "test_cost_fields", "creative_presence", "evidence_recall", "evidence_precision"]


def agreement(plan: dict, gold: dict) -> dict:
    out = {}
    mine_a = [a for a in _col(plan, "allocations") or [] if isinstance(a, dict)]
    gold_a = _col(gold, "allocations") or []
    km = {(a.get("ad_variant_id"), _scope_id(a)): _f(a.get("allocation_usd")) for a in mine_a}
    kg = {(a["ad_variant_id"], _scope_id(a)): _f(a["allocation_usd"]) for a in gold_a}
    out["allocations_exact"] = float(km == kg)
    out["funded_pairs_f1"] = _f1(set(km), set(kg))
    common = set(km) & set(kg)
    out["amounts_on_matched_pairs"] = round(sum(km[k] == kg[k] for k in common) / len(common), 3) if common else None
    out["unallocated"] = float(_close(_col(plan, "unallocated_budget_usd"), _col(gold, "unallocated_budget_usd")))

    dm_m = {(m.get("ad_variant_id"), _scope_id(m)): m for m in _col(plan, "decision_metrics") or [] if isinstance(m, dict)}
    vals = stats = meets = n = 0
    for g in _col(gold, "decision_metrics") or []:
        n += 1
        m = dm_m.get((g["ad_variant_id"], _scope_id(g)))
        if not m:
            continue
        gp, gs, mp, ms = g["primary"], g["secondary"], m.get("primary") or {}, m.get("secondary") or {}
        vals += (_close(gp.get("value"), mp.get("value")) + _close(gs.get("value"), ms.get("value"))) / 2
        stats += ((gp.get("status") == mp.get("status")) + (gs.get("status") == ms.get("status"))) / 2
        meets += gs.get("meets_limit") == ms.get("meets_limit")
    out["metric_values"] = round(vals / n, 3) if n else None
    out["metric_statuses"] = round(stats / n, 3) if n else None
    out["meets_limit"] = round(meets / n, 3) if n else None

    cm = [c for c in _col(plan, "comparisons") or [] if isinstance(c, dict)]
    cg = _col(gold, "comparisons") or []
    an_m = {c.get("comparison_id") for c in cm if c.get("status") == "analyzed"}
    an_g = {c.get("comparison_id") for c in cg if c.get("status") == "analyzed"}
    out["analyzed_comparisons"] = _f1(an_m, an_g) if (an_m or an_g) else None
    pr_m = any(c.get("status") == "proposed" for c in cm)
    pr_g = any(c.get("status") == "proposed" for c in cg)
    out["proposed_test"] = float(pr_m == pr_g)
    gcost = [c for c in cg if "estimated_cost_usd" in c]
    if gcost:
        mcost = [c for c in cm if "estimated_cost_usd" in c]
        if not mcost:
            out["test_cost_fields"] = 0.0
        else:
            g0, m0 = gcost[0], mcost[0]
            keys = ["estimated_cost_usd", "available_for_test_usd", "fits_budget"] + (["fits_deadline"] if "fits_deadline" in g0 else [])
            out["test_cost_fields"] = round(sum(_close(g0.get(k), m0.get(k)) for k in keys) / len(keys), 3)
    else:
        out["test_cost_fields"] = None
    out["creative_presence"] = float(bool(_col(plan, "creative_recommendations")) == bool(_col(gold, "creative_recommendations")))
    em = {e.get("source_id") for e in _col(plan, "evidence_refs") or [] if isinstance(e, dict)}
    eg = {e["source_id"] for e in _col(gold, "evidence_refs") or []}
    out["evidence_recall"] = round(len(em & eg) / len(eg), 3) if eg else None
    out["evidence_precision"] = round(len(em & eg) / len(em), 3) if em else None
    return out


def mean_scores(rows: list[dict]) -> dict:
    out = {}
    for f in FIELDS:
        vals = [r[f] for r in rows if r.get(f) is not None]
        out[f] = (round(sum(vals) / len(vals), 3), len(vals)) if vals else (None, 0)
    return out
