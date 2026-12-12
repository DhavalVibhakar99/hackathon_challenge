"""LLM planner: one session per case, run in rounds.

Division of labour (see code/DECISIONS.md):
* The model reads the request and evidence, extracts question-specific rules, judges creative
  compliance from the actual media (``inspect_media``), interprets completed comparisons,
  designs tests and writes recommendations and the rationale.
* Code does every computation and check: allocation under caps (``run_allocator``), validation
  (``check_allocations``), arithmetic (``calc``), and on ``submit_plan`` it fills decision
  metrics from the records, adds the reports behind funded pairs, computes test cost and
  timing, recomputes the unallocated amount and rejects plans that break hard rules.

A round is one model response per active case. In batch mode every active case's next
request goes into one Message Batch; in sync mode cases run in parallel threads. Every step
is written to ``code/traces/<run_id>/<case_id>.json``.
"""
from __future__ import annotations

import ast
import json
import operator
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

from . import llm, media
from .allocator import allocate
from .context import build_context, render
from .data import Dataset
from .metrics import pair_metrics
from .plan_builder import baseline_plan, decision_metrics, pair_evidence_refs
from .prompts import FIRST_TURN, LAST_ROUND, NUDGE_SUBMIT, SYSTEM, TOOLS
from .validator import Issue, check_budget_and_caps, check_funded_pairs, repair, validate

CODE_DIR = Path(__file__).resolve().parents[1]
TRACE_ROOT = CODE_DIR / "traces"
MAX_ROUNDS = 8


# --------------------------------------------------------------------------- small helpers
def _pair(s: str) -> tuple[str, str] | None:
    """'scope_X/ad_Y' (either order) -> (scope_X, ad_Y)."""
    parts = [p.strip() for p in str(s).replace("|", "/").replace(",", "/").split("/") if p.strip()]
    if len(parts) != 2:
        return None
    a, b = parts
    if a.startswith("ad_") and b.startswith("scope_"):
        a, b = b, a
    return (a, b) if a.startswith("scope_") and b.startswith("ad_") else None


def _j(x) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), default=str)


_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_FUN = {"round": round, "min": min, "max": max, "abs": abs, "sum": sum}


def safe_eval(expr: str):
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 10:
                raise ValueError("exponent too large")
            return _BIN[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, (ast.List, ast.Tuple)):
            return [ev(e) for e in n.elts]
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUN and not n.keywords:
            return _FUN[n.func.id](*[ev(a) for a in n.args])
        raise ValueError(f"unsupported expression element {type(n).__name__}")
    v = ev(ast.parse(expr.replace("$", ""), mode="eval"))   # commas only separate arguments
    return round(v, 6) if isinstance(v, float) else v


def _sanitize_content(content: list) -> list:
    """Assistant content to send back: known block types with only their API fields;
    thinking blocks are passed back unchanged."""
    keep = {"text": ("type", "text"), "thinking": ("type", "thinking", "signature"),
            "redacted_thinking": ("type", "data"), "tool_use": ("type", "id", "name", "input")}
    out = []
    for b in content or []:
        k = keep.get(b.get("type"))
        if k:
            out.append({f: b[f] for f in k if f in b})
    return out


def _strip_images(x):
    """Copy of a message structure with base64 image data replaced by a short marker (traces)."""
    if isinstance(x, dict):
        if x.get("type") == "image":
            return {"type": "image", "note": x.get("_note", "image omitted from trace")}
        return {k: _strip_images(v) for k, v in x.items() if k != "_note"}
    if isinstance(x, list):
        return [_strip_images(v) for v in x]
    return x


def _strip_notes(x):
    if isinstance(x, dict):
        return {k: _strip_notes(v) for k, v in x.items() if k != "_note"}
    if isinstance(x, list):
        return [_strip_notes(v) for v in x]
    return x


# --------------------------------------------------------------------------- tools
class CaseTools:
    def __init__(self, ds: Dataset, req: dict, ctx: dict):
        self.ds, self.req, self.ctx = ds, req, ctx
        self.ad_ids = {a["ad_id"] for a in ctx["ads"]}
        self.value_terms = None

    # ---- run_allocator
    def run_allocator(self, args: dict):
        excl = set()
        for e in args.get("exclude") or []:
            p = _pair(e)
            excl.add(p if p else str(e).strip())
        vt = args.get("value_per_outcome") or None
        if vt:
            self.value_terms = {k: float(v) for k, v in vt.items()}
        caps = {p: float(v) for k, v in (args.get("cap_overrides") or {}).items() if (p := _pair(k))}
        shared = [{"members": [p for m in g.get("members", []) if (p := _pair(m))], "max_usd": float(g["max_usd"])}
                  for g in args.get("shared_caps") or [] if "max_usd" in g]
        blocks = {p: float(v) for k, v in (args.get("whole_blocks") or {}).items() if (p := _pair(k))}
        budget = float(self.req["budget_usd"])
        if args.get("budget") is not None:
            budget = min(budget, float(args["budget"]))
        mo = args.get("min_outcomes")
        pairs = pair_metrics(self.ds, self.req, self.value_terms, mo)
        res = allocate(self.ds, self.req, pairs, min_outcomes=mo, excluded=excl,
                       one_ad_per_scope=bool(args.get("one_ad_per_scope")), budget=budget,
                       cap_overrides=caps, shared_caps=shared, round_down_to=blocks)

        def row(p):
            return {"pair": f"{p.scope_id}/{p.ad_id}", "spend_usd": p.spend_usd, "outcomes": p.outcomes,
                    "primary": [p.primary_name, p.primary_value, p.outcome_status],
                    "secondary": [p.sec_value_pct, p.sec_status, p.meets_limit]}
        return {"applied": {"exclude": sorted(map(str, excl)), "min_outcomes": mo, "value_per_outcome": self.value_terms,
                            "cap_overrides": {f"{a}/{b}": v for (a, b), v in caps.items()},
                            "shared_caps": [{"members": [f"{a}/{b}" for a, b in g["members"]], "max_usd": g["max_usd"]}
                                            for g in shared],
                            "whole_blocks": {f"{a}/{b}": v for (a, b), v in blocks.items()}, "budget": budget},
                "allocations": [{"pair": f"{a.scope_id}/{a.ad_id}", "allocation_usd": a.amount, "capped_by": a.cap_reason}
                                for a in res.allocations],
                "unallocated_usd": res.unallocated,
                "ranked_candidates": [row(p) for p in res.candidates],
                "rejected": [{"pair": f"{p.scope_id}/{p.ad_id}", "reason": why} for p, why in res.rejected]}

    # ---- check_allocations
    def _allocs(self, items):
        return [{"ad_variant_id": a.get("ad_variant_id"), "scope": {"scope_id": a.get("scope_id")},
                 "allocation_usd": a.get("allocation_usd")} for a in items or []]

    def check_allocations(self, args: dict):
        allocs = self._allocs(args.get("allocations"))
        total = sum(float(a["allocation_usd"] or 0) for a in allocs)
        plan = {"allocations": allocs, "unallocated_budget_usd": float(self.req["budget_usd"]) - total}
        issues = check_budget_and_caps(self.ds, self.req, plan) + check_funded_pairs(self.ds, self.req, plan)
        return {"total_usd": round(total, 2), "unallocated_usd": round(float(self.req["budget_usd"]) - total, 2),
                "problems": [str(i) for i in issues] or ["none"]}

    # ---- calc
    def calc(self, args: dict):
        out = {}
        for k, e in (args.get("expressions") or {}).items():
            try:
                out[k] = safe_eval(str(e))
            except Exception as ex:
                out[k] = f"error: {ex}"
        return out

    # ---- inspect_media (returns tool_result content blocks)
    def inspect_media(self, args: dict) -> list:
        ad = args.get("ad_id")
        if ad not in self.ad_ids:
            raise ValueError(f"{ad} is not in this case's evidence pack")
        a = self.ds.ads[ad]
        path = self.ds.media_abspath(ad)
        if path is None:
            raise ValueError(f"{ad} has no media file")
        desc = (next((x for x in self.ctx["ads"] if x["ad_id"] == ad), {}) or {}).get("media_description")
        blocks = []
        if path.suffix.lower() == ".mp4":
            dur = media.ffprobe_duration(path)
            s = float(args.get("start_s", 0.0))
            e = float(args.get("end_s", dur))
            frames = media.window_frames(path, s, e, int(args.get("max_frames") or 6))
            note = {"ad_id": ad, "media_path": a["media_path"], "duration_s": round(dur, 3),
                    "window_s": [round(s, 3), round(min(e, dur), 3)], "frames": [media.mmss(t) for t, _ in frames]}
            if isinstance(desc, dict) and desc.get("timeline"):
                note["description_in_window"] = [t for t in desc["timeline"]
                                                 if t.get("end_s", 1e9) >= s and t.get("start_s", 0) <= e]
            blocks.append({"type": "text", "text": _j(note)})
            for t, fp in frames:
                blocks.append({"type": "text", "text": f"Frame at {media.mmss(t)} ({t:.2f}s)"})
                blocks.append(media.image_block(fp) | {"_note": f"{ad} frame {media.mmss(t)} ({fp.name})"})
        else:
            top, bot = float(args.get("crop_top_pct", 0)), float(args.get("crop_bottom_pct", 100))
            fp = media.cropped_still(path, top, bot) if (top, bot) != (0.0, 100.0) else media._prepare_still(path)
            blocks.append({"type": "text", "text": _j({"ad_id": ad, "media_path": a["media_path"],
                                                       "band_pct_of_height": [top, bot]})})
            blocks.append(media.image_block(fp) | {"_note": f"{ad} image band {top:g}-{bot:g}% ({fp.name})"})
        return blocks

    # ---- submit_plan
    def build_plan(self, args: dict, final_round: bool) -> tuple[dict, list[Issue], list[str]]:
        notes = []
        if args.get("value_per_outcome"):
            self.value_terms = {k: float(v) for k, v in args["value_per_outcome"].items()}
        pairs = pair_metrics(self.ds, self.req, self.value_terms)
        allocs = self._allocs(args.get("allocations"))
        funded = [(a["scope"]["scope_id"], a["ad_variant_id"]) for a in allocs]
        wanted = [p for m in args.get("metric_pairs") or [] if (p := _pair(m))]
        for f in funded:
            if f not in wanted:
                wanted.append(f)
        by_pair = {(p.scope_id, p.ad_id): p for p in pairs}
        dm_map = {(m["scope"]["scope_id"], m["ad_variant_id"]): m
                  for m in decision_metrics(self.ds, self.req, pairs, set(wanted), self.value_terms)}
        dms = [dm_map[w] for w in wanted if w in dm_map]
        missing = [f"{s}/{a}" for s, a in wanted if (s, a) not in by_pair]
        if missing:
            notes.append(f"metric_pairs without case deliveries by as_of (not reported): {missing}")
        dms += [m for m in args.get("extra_decision_metrics") or [] if isinstance(m, dict)]

        refs = [r for r in args.get("evidence_refs") or [] if isinstance(r, dict)]
        cited = {r.get("source_id") for r in refs}
        for s, a in funded:
            p = by_pair.get((s, a))
            if p is None:
                continue
            for r in pair_evidence_refs(self.ds, self.req, p):
                if r["source_id"] not in cited:
                    refs.append(r)
                    cited.add(r["source_id"])
            if s not in cited:
                sc = self.ds.scopes.get(s, {})
                refs.append({"source_id": s, "detail": f"{sc.get('region')} {sc.get('audience')}: eligible, cap ${sc.get('max_spend_usd')}."})
                cited.add(s)
        if self.req["case_id"] not in cited:
            refs.insert(0, {"source_id": self.req["case_id"], "detail": f"Request: ${self.req['budget_usd']} budget, "
                            f"{self.req['secondary_metric']} {self.req['secondary_operator']} {self.req['secondary_limit_pct']}%."})

        total = sum(float(a["allocation_usd"] or 0) for a in allocs)
        comps = []
        for c in args.get("comparisons") or []:
            c = dict(c)
            ci = c.pop("cost_inputs", None)
            if ci:
                est = float(ci.get("per_arm_usd", 0)) * int(ci.get("arms", 2)) + float(ci.get("one_time_fees_usd") or 0)
                c["estimated_cost_usd"] = int(est) if est == int(est) else round(est, 2)
            if c.get("estimated_cost_usd") is not None:
                avail = round(float(self.req["budget_usd"]) - total, 2)
                c["available_for_test_usd"] = int(avail) if avail == int(avail) else avail
            ti = c.pop("timing_inputs", None)
            if ti:
                try:
                    end = date.fromisoformat(ti["start_date"]) + timedelta(days=int(ti["delivery_days"]) + int(ti["reporting_days"]))
                    c["fits_deadline"] = end <= date.fromisoformat(ti["needed_by"])
                    c["result_expected_on"] = end.isoformat()
                except (KeyError, ValueError) as ex:
                    notes.append(f"timing_inputs ignored: {ex}")
            if c.get("status") == "proposed":
                c["comparison_id"] = None
            comps.append(c)

        plan = {"allocations": allocs, "unallocated_budget_usd": 0, "decision_metrics": dms,
                "creative_recommendations": [r for r in args.get("creative_recommendations") or [] if isinstance(r, dict)],
                "comparisons": comps, "evidence_refs": refs, "rationale": args.get("rationale") or ""}
        plan = repair(self.ds, self.req, plan)
        issues = validate(self.ds, self.req, plan, pairs=pairs)
        if final_round:  # last chance: drop citations that cannot be valid instead of failing
            bad = {i.message.split()[0] for i in issues if i.check in ("evidence_ref", "as_of_leak")}
            if bad:
                plan["evidence_refs"] = [r for r in plan["evidence_refs"] if r.get("source_id") not in bad]
                notes.append(f"dropped invalid citations on the last round: {sorted(bad)}")
                issues = validate(self.ds, self.req, plan, pairs=pairs)
        return plan, issues, notes


# --------------------------------------------------------------------------- session
class CaseSession:
    def __init__(self, ds: Dataset, req: dict, model: str, effort: str | None, max_rounds: int = MAX_ROUNDS,
                 max_tokens: int = 16000):
        self.ds, self.req, self.model, self.effort = ds, req, model, effort
        self.case_id = req["case_id"]
        self.max_rounds, self.max_tokens = max_rounds, max_tokens
        self.ctx = build_context(ds, req)
        self.tools = CaseTools(ds, req, self.ctx)
        self.messages = [{"role": "user", "content": FIRST_TURN.format(context=render(self.ctx))}]
        self.round = 0
        self.done = False
        self.plan = None
        self.fallback = None
        self.errors_in_row = 0
        self.trace = {"case_id": self.case_id, "model": model, "effort": effort or llm.DEFAULT_EFFORT,
                      "run_id": llm.RUN_ID, "started": time.time(), "context_chars": len(self.messages[0]["content"]),
                      "context_source_ids": len(self.ctx["allowed_source_ids"]), "steps": []}

    def params(self) -> dict:
        return llm.build_params(_strip_notes(self.messages), system=[{"type": "text", "text": SYSTEM}],
                                model=self.model, max_tokens=self.max_tokens, tools=TOOLS, effort=self.effort)

    def _step(self, **kw):
        self.trace["steps"].append({"round": self.round, **kw})

    def consume(self, msg: dict):
        """Advance the session with one model response."""
        self.round += 1
        if "error" in msg:
            self.errors_in_row += 1
            self._step(kind="api_error", error=msg)
            if self.errors_in_row >= 3:
                self._finish_fallback(f"API errors: {msg.get('error')}")
            return
        self.errors_in_row = 0
        content = msg.get("content") or []
        stop = msg.get("stop_reason")
        self._step(kind="model", stop_reason=stop, usage=msg.get("usage"),
                   text=llm.text_of(msg), tool_calls=[{"name": b["name"], "input": b["input"]} for b in llm.tool_uses(msg)])
        if stop == "refusal":
            self._finish_fallback("model refusal")
            return
        if stop == "max_tokens" and not llm.tool_uses(msg):
            if self.max_tokens >= 64000:
                self._finish_fallback("output hit max_tokens at 64000")
                return
            self.max_tokens = min(self.max_tokens * 2, 64000)
            self._step(kind="note", note=f"max_tokens reached; retrying with {self.max_tokens}")
            return
        self.messages.append({"role": "assistant", "content": _sanitize_content(content)})
        uses = llm.tool_uses(msg)
        last = self.round >= self.max_rounds - 1
        if not uses:
            self.messages.append({"role": "user", "content": LAST_ROUND if last else NUDGE_SUBMIT})
            if self.round >= self.max_rounds:
                self._finish_fallback("no plan submitted")
            return
        results = []
        for b in uses:
            name, args = b["name"], b.get("input") or {}
            t0 = time.time()
            try:
                if name == "submit_plan":
                    plan, issues, notes = self.tools.build_plan(args, final_round=last)
                    errs = [i for i in issues if i.severity == "error"]
                    self._step(kind="submit", accepted=not errs, issues=[str(i) for i in issues], notes=notes)
                    if not errs:
                        self.plan = plan
                        self.trace["validator_warnings"] = [str(i) for i in issues]
                        self.trace["submit_notes"] = notes
                        out = {"accepted": True, "warnings": [str(i) for i in issues]}
                    else:
                        out = {"accepted": False, "fix_these": [str(i) for i in errs],
                               "warnings": [str(i) for i in issues if i.severity == "warn"]}
                    results.append({"type": "tool_result", "tool_use_id": b["id"], "content": _j(out),
                                    **({} if not errs else {"is_error": True})})
                elif name == "inspect_media":
                    blocks = self.tools.inspect_media(args)
                    self._step(kind="tool", name=name, input=args,
                               output=[x.get("text") or x.get("_note") for x in blocks], seconds=round(time.time() - t0, 2))
                    results.append({"type": "tool_result", "tool_use_id": b["id"], "content": blocks})
                elif name in ("run_allocator", "check_allocations", "calc"):
                    out = getattr(self.tools, name)(args)
                    self._step(kind="tool", name=name, input=args, output=out, seconds=round(time.time() - t0, 2))
                    results.append({"type": "tool_result", "tool_use_id": b["id"], "content": _j(out)})
                else:
                    raise ValueError(f"unknown tool {name}")
            except Exception as ex:
                self._step(kind="tool_error", name=name, input=args, error=str(ex))
                results.append({"type": "tool_result", "tool_use_id": b["id"], "content": f"error: {ex}", "is_error": True})
        if self.plan is not None:
            self._finish()
            return
        if self.round >= self.max_rounds:
            self._finish_fallback("round limit reached without an accepted plan")
            return
        if last:
            results.append({"type": "text", "text": LAST_ROUND})
        self.messages.append({"role": "user", "content": results})

    def _finish(self):
        self.done = True
        self.trace.update(finished=time.time(), rounds=self.round, fallback=None, final_plan=self.plan)

    def _finish_fallback(self, why: str):
        self.plan = repair(self.ds, self.req, baseline_plan(self.ds, self.req))
        self.plan["rationale"] = self.plan["rationale"] + " (Engine fallback: the planner did not return a valid plan.)"
        self.fallback = why
        self.done = True
        self.trace.update(finished=time.time(), rounds=self.round, fallback=why, final_plan=self.plan)

    def save_trace(self, trace_dir: Path):
        trace_dir.mkdir(parents=True, exist_ok=True)
        t = dict(self.trace)
        t["messages"] = _strip_images(self.messages)
        (trace_dir / f"{self.case_id}.json").write_text(json.dumps(t, indent=1, ensure_ascii=False, default=str),
                                                         encoding="utf-8")


# --------------------------------------------------------------------------- drivers
def run_planner(ds: Dataset, reqs: list[dict], run_dir: Path | None = None, model: str | None = None,
                use_batch: bool = False, effort: str | None = None, max_rounds: int = MAX_ROUNDS,
                workers: int = 8, trace_dir: Path | None = None, poll_seconds: int = 30, log=print) -> dict:
    trace_dir = trace_dir or (TRACE_ROOT / llm.RUN_ID)
    sessions = [CaseSession(ds, r, llm.planner_model(r["case_id"], model), effort, max_rounds) for r in reqs]
    if use_batch:
        while True:
            active = [s for s in sessions if not s.done]
            if not active:
                break
            items = [llm.BatchItem(f"{s.case_id}_r{s.round}", s.params(), tag="planner", case_id=s.case_id)
                     for s in active]
            log(f"round {max(s.round for s in active) + 1}: {len(items)} active cases")
            res = llm.batch_call(items, poll_seconds=poll_seconds, label=f"{llm.RUN_ID}-planner",
                                 on_poll=lambda b: log(f"  batch {b.id}: {b.processing_status} {getattr(b, 'request_counts', '')}"))
            for s, it in zip(active, items):
                s.consume(res[it.custom_id])
                if s.done:
                    s.save_trace(trace_dir)
    else:
        def run_one(s: CaseSession):
            while not s.done:
                try:
                    p = s.params()
                    msg = llm.call(p["messages"], system=p["system"], model=s.model, max_tokens=s.max_tokens,
                                   tools=TOOLS, effort=s.effort, tag="planner", case_id=s.case_id)
                except Exception as ex:   # SDK already retried transient errors
                    msg = {"error": type(ex).__name__, "detail": str(ex)[:500]}
                s.consume(msg)
            s.save_trace(trace_dir)
            return s
        with ThreadPoolExecutor(max(1, workers)) as ex:
            list(ex.map(run_one, sessions))
    for s in sessions:
        if not (trace_dir / f"{s.case_id}.json").exists():
            s.save_trace(trace_dir)
    fb = [s.case_id for s in sessions if s.fallback]
    log(f"planner done: {len(sessions)} cases, {len(fb)} engine fallbacks {fb[:10]}")
    return {s.case_id: s.plan for s in sessions}
