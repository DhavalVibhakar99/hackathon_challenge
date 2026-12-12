"""Constraint-respecting budget allocator.

Inputs are the per-(scope, ad) metrics from ``metrics.py`` plus scope caps and
ad-specific limits. The planner (LLM) may pass extra exclusions or a minimum
outcome count it extracted from the request text; the allocator enforces all
hard limits so the final plan can never exceed budget, scope caps or ad caps."""
from __future__ import annotations

from dataclasses import dataclass, field

from .data import Dataset
from .metrics import PairMetrics


@dataclass
class Allocation:
    ad_id: str
    scope_id: str
    amount: float
    cap_reason: str


@dataclass
class AllocationResult:
    allocations: list
    unallocated: float
    candidates: list            # qualifying pairs in rank order
    rejected: list              # (pair, reason)
    scope_room: dict            # scope_id -> remaining room after allocation
    limit_refs: dict = field(default_factory=dict)   # (scope, ad) -> limit_id used


def active_ad_limit(ds: Dataset, scope_id: str, ad_id: str, as_of: str):
    """Latest ad limit that was published and in effect by as_of."""
    rows = [r for r in ds.scope_ad_limits(scope_id, as_of)
            if r["ad_id"] == ad_id and r["visible"] and r["effective_on"] <= as_of]
    if not rows:
        return None
    rows.sort(key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]))
    return rows[-1]


def qualify(pm: PairMetrics, scope: dict, min_outcomes: int | None, excluded: set) -> str | None:
    """Return a rejection reason or None if the pair can be funded."""
    if (pm.scope_id, pm.ad_id) in excluded or pm.ad_id in excluded or pm.scope_id in excluded:
        return "excluded by request constraints"
    if not scope.get("eligible"):
        return "scope not eligible"
    if not scope.get("max_spend_usd"):
        return "scope has no spend room"
    if pm.outcome_status != "confirmed":
        return f"primary outcome {pm.outcome_status} at cutoff"
    if pm.sec_status != "confirmed":
        return f"secondary metric {pm.sec_status} at cutoff"
    if not pm.meets_limit:
        return "fails secondary limit"
    if pm.efficiency is None or pm.efficiency <= 0:
        return "no positive primary result"
    if min_outcomes and (pm.outcomes or 0) < min_outcomes:
        return f"fewer than {min_outcomes} confirmed outcomes"
    return None


def allocate(ds: Dataset, req: dict, pairs: list[PairMetrics], min_outcomes: int | None = None,
             excluded: set | None = None, one_ad_per_scope: bool = False, budget: float | None = None,
             cap_overrides: dict | None = None, shared_caps: list | None = None,
             round_down_to: dict | None = None, rank_key=None) -> AllocationResult:
    """cap_overrides: {(scope_id, ad_id): usd} lowers a pair's cap (never raises it).
    shared_caps: [{"members": [(scope_id, ad_id), ...], "max_usd": x}] caps the sum over members.
    round_down_to: {(scope_id, ad_id): block_usd} books whole blocks only (amount rounded down).
    rank_key: optional sort key over PairMetrics replacing the default efficiency ranking."""
    excluded = excluded or set()
    cap_overrides = cap_overrides or {}
    round_down_to = round_down_to or {}
    groups = [{"members": set(map(tuple, g["members"])), "room": float(g["max_usd"])} for g in (shared_caps or [])]
    budget = float(req["budget_usd"]) if budget is None else budget
    scopes = {s["scope_id"]: s for s in ds.case_scopes(req["case_id"])}
    room = {sid: float(s["max_spend_usd"] or 0) if s["eligible"] else 0.0 for sid, s in scopes.items()}
    cands, rejected, limit_refs = [], [], {}
    for pm in pairs:
        reason = qualify(pm, scopes[pm.scope_id], min_outcomes, excluded)
        if reason:
            rejected.append((pm, reason))
        else:
            cands.append(pm)
    # Rank: best efficiency first; ties -> more outcomes, then lower secondary rate.
    cands.sort(key=rank_key or (lambda p: (-p.efficiency, -(p.outcomes or 0), p.sec_value_pct or 0, p.ad_id)))
    allocations, remaining, funded_scopes = [], budget, set()
    for pm in cands:
        if remaining <= 0:
            break
        if one_ad_per_scope and pm.scope_id in funded_scopes:
            continue
        cap = room[pm.scope_id]
        reason = "scope cap"
        lim = active_ad_limit(ds, pm.scope_id, pm.ad_id, req["as_of"])
        if lim is not None:
            limit_refs[(pm.scope_id, pm.ad_id)] = lim["limit_id"]
            if lim["max_spend_usd"] is not None and lim["max_spend_usd"] < cap:
                cap, reason = float(lim["max_spend_usd"]), "ad limit"
        key = (pm.scope_id, pm.ad_id)
        if key in cap_overrides and float(cap_overrides[key]) < cap:
            cap, reason = float(cap_overrides[key]), "request cap"
        for g in groups:
            if key in g["members"] and g["room"] < cap:
                cap, reason = g["room"], "shared cap"
        amt = min(cap, remaining)
        if amt < cap:
            reason = "budget"
        if key in round_down_to and float(round_down_to[key]) > 0:
            block = float(round_down_to[key])
            amt = block * int((amt + 1e-9) // block)
            reason += ", whole blocks"
        if amt <= 0:
            continue
        amt = round(amt, 2)
        for g in groups:
            if key in g["members"]:
                g["room"] -= amt
        allocations.append(Allocation(pm.ad_id, pm.scope_id, amt, reason))
        room[pm.scope_id] -= amt
        remaining -= amt
        funded_scopes.add(pm.scope_id)
    return AllocationResult(allocations, round(remaining, 2), cands, rejected, room, limit_refs)
