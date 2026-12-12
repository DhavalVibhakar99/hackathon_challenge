"""Per-case evidence pack.

``build_context`` gathers everything the planner may need for one request, with every
dated record labelled ``visible`` (published on or before ``as_of``) or not. Records
published after the cutoff stay in the pack only as dated placeholders (no counts), so the
planner can explain *why* a pending result cannot change today's decision without ever
seeing the future value.

``render`` turns the pack into a compact text block for the prompt, and
``allowed_source_ids`` is the set of IDs the plan may cite (used by the validator).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

from .allocator import active_ad_limit, allocate
from .data import Dataset
from .metrics import delivery_evidence, pair_metrics

CODE_DIR = Path(__file__).resolve().parents[1]
MEDIA_DESC_DIR = CODE_DIR / "cache" / "media"

ID_RE = re.compile(r"\b(delivery|ad|scope|ab-test|arm|outcome-report|secondary-report|ad-limit|video-segment|campaign|case)_\d+\b")


def _clean(d: dict, drop=()) -> dict:
    return {k: v for k, v in d.items() if v not in (None, "", [], {}) and k not in drop}


def _visible(row: dict, as_of: str, date_key: str = "reported_on") -> bool:
    return (row.get(date_key) or "9999") <= as_of


def referenced_ids(text: str) -> list[str]:
    seen, out = set(), []
    for m in ID_RE.finditer(text or ""):
        if m.group(0) not in seen:
            seen.add(m.group(0))
            out.append(m.group(0))
    return out


def load_media_description(ds: Dataset, ad_id: str) -> dict | None:
    a = ds.ads.get(ad_id)
    if not a or not a.get("media_path"):
        return None
    p = MEDIA_DESC_DIR / (Path(a["media_path"]).stem + ".json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# --------------------------------------------------------------------------- records
def _report_view(r: dict, as_of: str, value_keys: tuple) -> dict:
    """Visible reports keep their values; future ones keep only id, dates and labels."""
    vis = _visible(r, as_of)
    base = {k: r.get(k) for k in r if k not in value_keys and k != "visible"}
    if vis:
        base.update({k: r.get(k) for k in value_keys})
    base["visible"] = vis
    return _clean(base) | {"visible": vis}


def delivery_record(ds: Dataset, d: dict, req: dict, all_events: bool = False) -> dict:
    as_of = req["as_of"]
    rec = {k: d[k] for k in ("delivery_id", "scope_id", "ad_id", "delivery_date", "impressions", "clicks",
                             "interactions", "video_starts", "spend_usd")}
    rec["delivered_by_as_of"] = d["delivery_date"] <= as_of
    outs = ds.outcome_reports(d["delivery_id"], as_of)
    if not all_events:
        outs = [o for o in outs if o["event"] == req["success_event"] or o["stage"] == "funnel"]
    rec["outcome_reports"] = [_report_view(o, as_of, ("count", "measurement_definition", "settles_on")) for o in outs]
    secs = ds.secondary_reports(d["delivery_id"], as_of)
    if not all_events:
        secs = [s for s in secs if s["metric"] == req["secondary_metric"]]
    rec["secondary_reports"] = [_report_view(s, as_of, ("numerator", "denominator", "window_days", "settles_on"))
                                for s in secs]
    segs = ds.video_segments(d["delivery_id"], as_of)
    if segs:
        vis = [s for s in segs if s["visible"]]
        rec["video_segments"] = [_report_view(s, as_of, ("playbacks_at_start", "playbacks_at_end", "cta_clicks"))
                                 for s in segs]
        if vis:
            rec["played_window_ms"] = [min(s["segment_start_ms"] for s in vis), max(s["segment_end_ms"] for s in vis)]
    ev = delivery_evidence(ds, d, req) if d["delivery_date"] <= as_of else None
    if ev:
        rec["evidence"] = _clean({"outcome_status": ev.outcome_status, "outcome_count": ev.outcome_count,
                                  "outcome_report_id": ev.outcome_report_id, "superseded": ev.superseded_report_ids,
                                  "secondary_status": ev.sec_status, "secondary_num": ev.sec_num,
                                  "secondary_den": ev.sec_den, "secondary_report_id": ev.sec_report_id,
                                  "pending_settles_on": ev.sec_settles_on or ev.outcome_settles_on})
    return _clean(rec, ())


def ad_record(ds: Dataset, ad_id: str, with_media: bool = True) -> dict:
    a = ds.ads.get(ad_id)
    if not a:
        return {"ad_id": ad_id, "missing": True}
    rec = _clean(dict(a))
    if with_media:
        m = load_media_description(ds, ad_id)
        if m:
            rec["media_description"] = m
        elif a.get("media_path"):
            rec["media_description"] = "not yet described"
    return rec


# --------------------------------------------------------------------------- pack
def build_context(ds: Dataset, req: dict, with_media: bool = True) -> dict:
    as_of = req["as_of"]
    case_id = req["case_id"]
    scopes = ds.case_scopes(case_id)
    scope_ids = {s["scope_id"] for s in scopes}
    refs = referenced_ids(req.get("question", ""))

    deliveries, ad_ids = [], set()
    for s in scopes:
        for d in ds.scope_deliveries(s["scope_id"]):
            deliveries.append(delivery_record(ds, d, req))
            ad_ids.add(d["ad_id"])

    # Records the question names that sit outside the case scopes (peer / reference extracts).
    referenced = []
    case_deliv_ids = {d["delivery_id"] for d in deliveries}
    for rid in refs:
        if rid.startswith("delivery_") and rid in ds.deliveries and rid not in case_deliv_ids:
            d = ds.deliveries[rid]
            rec = delivery_record(ds, d, req, all_events=True)
            rec["scope"] = _clean(ds.scopes.get(d["scope_id"], {}))
            referenced.append(rec)
            ad_ids.add(d["ad_id"])
        elif rid.startswith("scope_") and rid in ds.scopes and rid not in scope_ids:
            referenced.append({"scope": _clean(ds.scopes[rid]),
                               "deliveries": [delivery_record(ds, d, req, all_events=True)
                                              for d in ds.scope_deliveries(rid)]})
        elif rid.startswith("ad_"):
            ad_ids.add(rid)

    limits = []
    for s in scopes:
        for lim in ds.scope_ad_limits(s["scope_id"], as_of):
            row = dict(lim)
            row["in_effect_at_as_of"] = lim["visible"] and lim["effective_on"] <= as_of
            limits.append(_clean(row) | {"visible": lim["visible"], "in_effect_at_as_of": row["in_effect_at_as_of"]})
    for lim in limits:
        ad_ids.add(lim["ad_id"])

    all_deliv = [d["delivery_id"] for d in deliveries] + [r["delivery_id"] for r in referenced if "delivery_id" in r]
    tests = []
    for cid, rows in sorted(ds.ab_tests_for_deliveries(all_deliv, as_of).items()):
        tests.append({"comparison_id": cid, "visible": all(r["visible"] for r in rows),
                      "arms": [_clean(r) | {"visible": r["visible"]} for r in rows]})
        for r in rows:
            d = ds.deliveries.get(r["delivery_id"])
            if d:
                ad_ids.add(d["ad_id"])

    campaign_ads = {a["ad_id"] for a in ds.campaign_ads(req["campaign_id"])}
    ads = [ad_record(ds, a, with_media) for a in sorted(campaign_ads | ad_ids, key=lambda x: int(x.split("_")[1]))]

    pairs = pair_metrics(ds, req)
    res = allocate(ds, req, pairs)
    engine = {
        "pairs": [_clean(asdict(p)) | {"meets_limit": p.meets_limit} for p in pairs],
        "baseline_allocations": [asdict(a) for a in res.allocations],
        "baseline_unallocated_usd": res.unallocated,
        "rejected": [{"scope_id": p.scope_id, "ad_id": p.ad_id, "reason": why} for p, why in res.rejected],
        "active_ad_limits": {f"{p.scope_id}/{p.ad_id}": lim["limit_id"]
                             for p in pairs if (lim := active_ad_limit(ds, p.scope_id, p.ad_id, as_of))},
    }

    ctx = {
        "request": dict(req),
        "brief": ds.brief(req["campaign_id"]),
        "brief_file": (ds.briefs.get(req["campaign_id"]) or {}).get("file"),
        "scopes": [_clean(s) | {"eligible": s["eligible"]} for s in scopes],
        "deliveries": deliveries,
        "referenced": referenced,
        "ad_limits": limits,
        "ab_tests": tests,
        "ads": ads,
        "engine": engine,
        "question_ids": refs,
    }
    ctx["allowed_source_ids"] = sorted(allowed_source_ids(ds, req, ctx))
    return ctx


def allowed_source_ids(ds: Dataset, req: dict, ctx: dict | None = None) -> set:
    """Every ID in the dataset that existed by ``as_of`` (reports published, deliveries run,
    limits reported, comparisons recorded), plus static records (case, campaign, scopes, ads)."""
    as_of = req["as_of"]
    ok = {req["case_id"], req["campaign_id"]}
    ok |= set(ds.scopes)
    ok |= set(ds.ads)
    ok |= {d for d, r in ds.deliveries.items() if r["delivery_date"] <= as_of}
    ok |= {r["report_id"] for r in ds.outcomes if r["reported_on"] <= as_of}
    ok |= {r["report_id"] for r in ds.secondaries if r["reported_on"] <= as_of}
    ok |= {r["limit_id"] for r in ds.ad_limits if r["reported_on"] <= as_of}
    ok |= {r["segment_report_id"] for r in ds.segments if r["reported_on"] <= as_of}
    for r in ds.ab_tests:
        if r["reported_on"] <= as_of:
            ok.add(r["comparison_id"])
            ok.add(r["arm_id"])
    return ok


def known_source_ids(ds: Dataset) -> set:
    """Every ID in the dataset regardless of date (to tell 'future' from 'made up')."""
    ids = set(ds.scopes) | set(ds.ads) | set(ds.deliveries)
    ids |= {r["report_id"] for r in ds.outcomes} | {r["report_id"] for r in ds.secondaries}
    ids |= {r["limit_id"] for r in ds.ad_limits} | {r["segment_report_id"] for r in ds.segments}
    ids |= {r["comparison_id"] for r in ds.ab_tests} | {r["arm_id"] for r in ds.ab_tests}
    ids |= {s["case_id"] for s in ds.scopes.values() if s["case_id"]}
    ids |= set(ds.briefs)
    return ids


# --------------------------------------------------------------------------- rendering
def _j(x) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), default=str)


def render(ctx: dict) -> str:
    """Compact, sectioned text for the planner prompt (one JSON object per line)."""
    req = ctx["request"]
    out = ["## REQUEST", _j({k: v for k, v in req.items() if v not in ("", None)}),
           f"## BRIEF ({ctx.get('brief_file')})", ctx["brief"].strip(),
           "## CASE SCOPES (eligible=1 can be funded; max_spend_usd is the scope cap)"]
    out += [_j(s) for s in ctx["scopes"]]
    out.append("## DELIVERIES IN CASE SCOPES (reports with visible=false were published after as_of; values hidden)")
    out += [_j(d) for d in ctx["deliveries"]]
    if ctx["referenced"]:
        out.append("## RECORDS NAMED IN THE QUESTION OUTSIDE THE CASE SCOPES")
        out += [_j(r) for r in ctx["referenced"]]
    out.append("## AD LIMITS (latest visible limit in effect at as_of controls; read `reason` text)")
    out += [_j(r) for r in ctx["ad_limits"]] or ["(none)"]
    out.append("## COMPLETED COMPARISONS (A/B)")
    out += [_j(t) for t in ctx["ab_tests"]] or ["(none)"]
    out.append("## ADS (catalog rows; media_description from frame-by-frame inspection)")
    out += [_j(a) for a in ctx["ads"]]
    out.append("## ENGINE (deterministic metrics per scope/ad at as_of, and the baseline allocation)")
    out.append(_j(ctx["engine"]))
    return "\n".join(out)
