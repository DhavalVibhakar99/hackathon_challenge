# Handoff from the claude.ai session (2026-12-12, ~07:40 ET)

Read this first in Claude Code. Copy `code/agent/*`, `log.txt` and this file into the repo root of your checkout
(same layout as the starter repo: `code/`, `dataset/`, `AGENTS.md`). Keep appending to `log.txt` per AGENTS.md.

## Status
- `code/agent/data.py` — evidence store over all SQLite/CSV/brief files; every report helper takes `as_of` and flags `visible`.
- `code/agent/metrics.py` — per-delivery evidence (latest visible outcome/secondary report, pending vs confirmed,
  skips "operational dashboard export"/"placeholder" counts) and per-(scope, ad) pooled metrics with status labels.
- `code/agent/allocator.py` — greedy constraint allocator: eligible scope, confirmed primary + confirmed passing
  secondary, ranked by efficiency, capped by scope `max_spend_usd`, active ad limit (latest with reported_on and
  effective_on <= as_of), and remaining budget.
- **Deterministic engine reproduces all 37 sample allocations exactly** (`python3 scratch_diff.py`, see below).
- `code/agent/llm.py` — Anthropic client with disk cache + usage log (`code/runs/usage.jsonl`). Reads
  `CAMPAIGN_AGENT_API_KEY` or `ANTHROPIC_API_KEY`. Models: `claude-sonnet-5-5` planner, `claude-haiku-5-5` vision.
- `code/agent/media.py` — ffmpeg frame extraction (0.5s step for <=16s videos, 1s otherwise) + Haiku vision
  descriptions cached per asset in `code/cache/media/`. Not yet run (needed API key). 88 assets: 60 jpg, 28 mp4 (564s).
- Not built yet: context pack, LLM planner/tool loop, output writer, evaluator, usage report, README, packaging.

## Key findings about the data
- Request `success_event` and `secondary_metric` always match event/metric names in the report tables exactly.
- Outcome snapshots: take the latest report visible at `as_of`. "Qualification review still open" rows have
  count NULL + settles_on → pending. "Signed review replacing the cumulative snapshot" / "Final unique qualifying
  outcomes after reconciliation" supersede earlier counts. "Operational dashboard export" is not decision-grade.
- Secondary reports: numerator NULL with settles_on → pending; must be confirmed AND pass the operator to fund.
- Scopes with `case_id` NULL are peer scopes (45). Ineligible scopes of the case still carry deliveries (traps:
  "30 Chicago requests came from an ineligible audience").
- `ad_limits.reason` is free text that carries most of the scored-set traps: trafficking handoffs ("max 4-second
  video slot, played portion must show the order-ahead message"), clearances requiring a visible creative element,
  "names the other market's parlour", signed finance terms ("Contribution is $9.20 per qualifying order before the
  per-order incentive"), signed vs provisional quotes, "Next booking proposal ... not approved for current booking".
  The LLM must read these and decide which ads are compliant, using the media descriptions and the video playback
  window (max `segment_end_ms` of that delivery's video segments = the portion that actually played).
- `ab_tests` text tells you to verify the treatment from the ad catalog + playback window; arms map to deliveries.

## Scored-set question families (500 rows, ~142 templates)
Most common sentences: "Use delivery_X as the reference extract" (57, peer/benchmark trap), "Explain which breakdown
matters" (44), "Require at least N confirmed outcomes before funding an unproven option" (40), creative go-live +
"Report both completed arms" + "Propose one follow-up A/B test" (30), shared caps across two ads with dated values (18),
"Recommend a follow-up test for ad_X only if the current cohort has a settled count of zero" (20), placement
approval requiring a creative element (20), fixed booking blocks ("Book at most one complete block ... round down")
(10), full-budget net-value reservations with incentives (10), test slots with $/arm + setup fee + review date (~14),
worst-case rate audits (Stripe), crop-to-top-76% image checks (Amul).

## Planned architecture (next steps)
1. Context pack per case (request, brief, scopes, delivery evidence incl. future reports flagged, ad limits with text,
   A/B arms with computed metrics, video segments, ad catalog + media descriptions, referenced deliveries, engine plan).
2. Sonnet planner with tools: `compute_plan(exclude, min_outcomes, value_per_outcome, shared_caps, ad_cap_overrides,
   one_ad_per_scope)`, `validate_allocations(allocs)` (for fixed blocks), `inspect_media(ad_id, window)`,
   `calc(expr)`, final `submit_plan`. Code fills decision_metrics numbers, recomputes unallocated, validates caps.
3. Evaluator: deterministic checks (schema, budget reconciliation, caps, eligibility, as_of leakage in evidence_refs,
   secondary limit) + Haiku judge for reasoning; score against the 37 samples; write evaluation.md (one verdict/case).
4. Full run → `output.csv`, `evaluation/usage_report.md`, README, `code.zip`, `chat_transcript.zip`.

## Sample check harness
```python
import sys, csv, json; sys.path.insert(0, "code")
from agent.data import Dataset; from agent.metrics import pair_metrics; from agent.allocator import allocate
ds = Dataset(); req = {r["case_id"]: r for r in csv.DictReader(open("dataset/sample_marketing_requests.csv"))}
for o in csv.DictReader(open("dataset/sample_output.csv")):
    r = req[o["case_id"]]; res = allocate(ds, r, pair_metrics(ds, r))
    got = sorted((a.ad_id, a.scope_id, a.amount) for a in res.allocations)
    exp = sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in json.loads(o["allocations_json"]))
    print(o["case_id"], got == exp)
```
