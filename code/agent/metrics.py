"""Deterministic metric calculator.

Given a request and the evidence store, compute for every (scope, ad) pair the
primary and secondary metrics that were knowable at ``as_of``, with explicit
status labels and the report IDs behind each number. The LLM planner never
does arithmetic itself; it reads these tables."""
from __future__ import annotations

import operator as _op
from dataclasses import dataclass, field, asdict

from .data import Dataset

OPS = {"<=": _op.le, ">=": _op.ge, "<": _op.lt, ">": _op.gt}

# Measurement definitions that mark a count as not decision-grade even if visible.
NON_QUALIFYING_HINTS = ("operational dashboard export", "dashboard placeholder", "includes repeated")


def _num(x):
    if x in (None, ""):
        return None
    try:
        return float(x)
    except ValueError:
        return None


def r2(x):
    return None if x is None else round(x + 0.0, 2)


@dataclass
class DeliveryEvidence:
    delivery_id: str
    scope_id: str
    ad_id: str
    delivery_date: str
    spend_usd: float
    impressions: int
    clicks: int
    video_starts: int | None
    outcome_count: int | None = None
    outcome_status: str = "unavailable"      # confirmed | pending | unavailable
    outcome_report_id: str | None = None
    outcome_settles_on: str | None = None
    outcome_definition: str | None = None
    superseded_report_ids: list = field(default_factory=list)
    funnel: dict = field(default_factory=dict)   # funnel event -> (count, report_id)
    sec_num: int | None = None
    sec_den: int | None = None
    sec_status: str = "unavailable"
    sec_report_id: str | None = None
    sec_settles_on: str | None = None
    sec_window_days: int | None = None
    future_reports: list = field(default_factory=list)  # reports published after as_of (context only)


def delivery_evidence(ds: Dataset, d: dict, req: dict) -> DeliveryEvidence:
    as_of = req["as_of"]
    ev = DeliveryEvidence(d["delivery_id"], d["scope_id"], d["ad_id"], d["delivery_date"], float(d["spend_usd"]),
                          d["impressions"], d["clicks"], d["video_starts"])
    outs = ds.outcome_reports(d["delivery_id"], as_of)
    target = [o for o in outs if o["event"] == req["success_event"]]
    vis = [o for o in target if o["visible"]]
    usable = [o for o in vis if not any(h in (o["measurement_definition"] or "").lower() for h in NON_QUALIFYING_HINTS)]
    if usable:
        o = usable[-1]
        ev.outcome_report_id = o["report_id"]
        ev.outcome_definition = o["measurement_definition"]
        ev.superseded_report_ids = [x["report_id"] for x in vis if x["report_id"] != o["report_id"]]
        if o["count"] is None:
            ev.outcome_status = "pending"
            ev.outcome_settles_on = o["settles_on"]
        else:
            ev.outcome_count = o["count"]
            ev.outcome_status = "confirmed"
    elif target:
        ev.outcome_status = "pending" if not vis else "unavailable"
        ev.outcome_settles_on = target[0]["reported_on"] if not vis else None
    for o in outs:
        if o["stage"] == "funnel" and o["visible"]:
            ev.funnel[o["event"]] = (o["count"], o["report_id"], o["measurement_definition"])
        if not o["visible"]:
            ev.future_reports.append({"report_id": o["report_id"], "event": o["event"], "reported_on": o["reported_on"]})
    secs = [s for s in ds.secondary_reports(d["delivery_id"], as_of) if s["metric"] == req["secondary_metric"]]
    svis = [s for s in secs if s["visible"]]
    if svis:
        s = svis[-1]
        ev.sec_report_id = s["report_id"]
        ev.sec_den = s["denominator"]
        ev.sec_window_days = s["window_days"]
        if s["numerator"] is None:
            ev.sec_status = "pending"
            ev.sec_settles_on = s["settles_on"]
        elif not s["denominator"]:
            ev.sec_status = "unavailable"
            ev.sec_num = s["numerator"]
        else:
            ev.sec_num = s["numerator"]
            ev.sec_status = "confirmed"
    elif secs:
        ev.sec_status = "pending"
        ev.sec_settles_on = secs[0]["reported_on"]
    for s in secs:
        if not s["visible"]:
            ev.future_reports.append({"report_id": s["report_id"], "metric": s["metric"], "reported_on": s["reported_on"]})
    return ev


@dataclass
class PairMetrics:
    scope_id: str
    ad_id: str
    delivery_ids: list
    spend_usd: float
    outcomes: int | None
    outcome_status: str
    primary_name: str
    primary_value: float | None
    primary_unit: str
    sec_num: int | None
    sec_den: int | None
    sec_value_pct: float | None
    sec_status: str
    meets_limit: bool | None
    efficiency: float | None          # higher is better, used for ranking
    outcome_report_ids: list
    sec_report_ids: list
    pending_until: str | None = None
    notes: list = field(default_factory=list)


def primary_for(req: dict, spend: float, outcomes: int | None, value_terms: dict | None = None, ad_id: str = None):
    """Return (name, value, unit, efficiency) for the request objective."""
    obj = req["objective"]
    if outcomes is None:
        name = {"cost_per_outcome": "cost_per_outcome", "net_value": "net_value_per_dollar",
                "max_confirmed_outcomes": "confirmed_outcomes"}.get(obj, obj)
        return name, None, "USD" if obj != "max_confirmed_outcomes" else "count", None
    if obj == "cost_per_outcome":
        if outcomes == 0:
            return "cost_per_outcome", None, "USD", 0.0
        return "cost_per_outcome", r2(spend / outcomes), "USD", outcomes / spend
    if obj == "max_confirmed_outcomes":
        return "confirmed_outcomes", outcomes, "count", (outcomes / spend if spend else None)
    if obj == "net_value":
        unit_value = None
        if value_terms and ad_id in value_terms:
            unit_value = value_terms[ad_id]
        elif _num(req.get("outcome_value_usd")) is not None:
            unit_value = _num(req["outcome_value_usd"]) - (_num(req.get("incentive_cost_usd")) or 0.0)
        if unit_value is None:
            return "net_value_per_dollar", None, "USD per USD", None
        net = outcomes * unit_value - spend
        return "net_value_per_dollar", r2(net / spend) if spend else None, "USD per USD", (net / spend if spend else None)
    return obj, None, "", None


def pair_metrics(ds: Dataset, req: dict, value_terms: dict | None = None, min_outcomes: int | None = None) -> list[PairMetrics]:
    as_of = req["as_of"]
    op = OPS.get(req["secondary_operator"], _op.le)
    limit = float(req["secondary_limit_pct"])
    out = []
    for sc in ds.case_scopes(req["case_id"]):
        by_ad = {}
        for d in ds.scope_deliveries(sc["scope_id"], as_of):
            by_ad.setdefault(d["ad_id"], []).append(delivery_evidence(ds, d, req))
        for ad_id, evs in by_ad.items():
            spend = sum(e.spend_usd for e in evs)
            statuses = {e.outcome_status for e in evs}
            if statuses == {"confirmed"}:
                outcomes, ostatus = sum(e.outcome_count for e in evs), "confirmed"
            elif "confirmed" in statuses:
                outcomes, ostatus = sum(e.outcome_count or 0 for e in evs), "partial_window"
            else:
                outcomes, ostatus = None, ("pending" if "pending" in statuses else "unavailable")
            sstat = {e.sec_status for e in evs}
            if sstat == {"confirmed"}:
                num, den = sum(e.sec_num for e in evs), sum(e.sec_den for e in evs)
                sval = r2(100.0 * num / den) if den else None
                sstatus = "confirmed" if den else "unavailable"
                meets = op(round(100.0 * num / den, 6), limit) if den else None
            else:
                num = None
                den = sum(e.sec_den or 0 for e in evs) or None
                sval, meets = None, None
                sstatus = "pending" if "pending" in sstat else "unavailable"
            pname, pval, punit, eff = primary_for(req, spend, outcomes if ostatus == "confirmed" else None, value_terms, ad_id)
            pend = [e.sec_settles_on for e in evs if e.sec_settles_on] + [e.outcome_settles_on for e in evs if e.outcome_settles_on]
            pm = PairMetrics(sc["scope_id"], ad_id, [e.delivery_id for e in evs], spend, outcomes, ostatus,
                             pname, pval, punit, num, den, sval, sstatus, meets, eff,
                             [e.outcome_report_id for e in evs if e.outcome_report_id],
                             [e.sec_report_id for e in evs if e.sec_report_id],
                             max(pend) if pend else None)
            if min_outcomes and outcomes is not None and outcomes < min_outcomes:
                pm.notes.append(f"below minimum of {min_outcomes} confirmed outcomes")
            out.append(pm)
    return out


def evidence_table(ds: Dataset, req: dict) -> list[dict]:
    """Per-delivery evidence rows for the LLM context."""
    rows = []
    for sc in ds.case_scopes(req["case_id"]):
        for d in ds.scope_deliveries(sc["scope_id"]):
            ev = delivery_evidence(ds, d, req)
            row = asdict(ev)
            row["delivered_after_as_of"] = d["delivery_date"] > req["as_of"]
            rows.append(row)
    return rows
