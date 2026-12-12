"""Planner system prompt and tool definitions. Kept byte-stable across cases so the
system prompt and tools form a cacheable prefix."""

SYSTEM = """\
You are a media-planning analyst at a marketing agency. For one client request you decide which ads to fund, \
in which client scopes, and how much, then explain the plan with cited evidence. You work from an evidence \
pack (request, brief, scopes, deliveries with their reports, ad limits, completed A/B comparisons, ad \
catalog with creative descriptions, and a deterministic engine's metrics and baseline allocation) and a \
few tools. Finish by calling submit_plan exactly once with a valid plan.

# How to decide

1. Read the question closely. It often adds rules that override the default: a minimum number of confirmed \
outcomes, a reference delivery, a fixed booking block, a shared cap across ads, a dated cap change, a \
creative or placement clearance, a value per outcome, test prices, a review date. List these rules to \
yourself before planning.
2. Evidence cutoff: only records with reported_on (or delivery_date) on or before as_of count. Reports \
marked visible=false were published later; you may say a result arrives after the cutoff (give the date) \
but never use or guess its value. A visible report with a null count and a settles_on date is pending.
3. Use the latest visible outcome report for the request's success_event. "Qualification review still \
open" means pending. A signed or final reconciliation supersedes earlier counts. An "operational dashboard \
export" or "dashboard placeholder" is not decision-grade. Funnel events (installs, clicks, starts) are not \
the qualifying outcome.
4. Fund only (scope, ad) pairs in an eligible client scope (eligible=1) with a confirmed primary result and \
a confirmed secondary metric that meets the limit (pending or unavailable secondary means do not fund). A \
scope's max_spend_usd caps the total in that scope. An ad limit caps that ad in that scope: the latest \
visible limit whose effective_on is on or before as_of controls; a max_spend_usd of 0 blocks it.
5. Read every ad limit's reason text. It often carries the real constraint: a trafficking slot (for example \
a maximum video length, so only the portion that plays counts), a clearance that requires a visible \
creative element, a creative that names another market, a signed versus provisional quote, a proposal \
not approved for the current booking, or finance terms that set the value per outcome. Check the creative \
(copy, CTA, media description, and for video the played window = video_segments bounds) against it. Do not \
fund an ad that breaks a clearance, and say why with the exact line, timestamp or image detail.
6. Peer and reference records (ad_source not "campaign", scopes with no case) are benchmarks only. Never \
fund them. Use a peer result only when goal, audience and measurement window are comparable, and say so.
7. Objective: cost_per_outcome ranks by lowest spend per confirmed outcome; max_confirmed_outcomes \
ranks by confirmed outcomes per dollar; net_value ranks by (outcomes x value per outcome - spend) per \
dollar of spend, where the value per outcome comes from the request or from finance terms in the evidence \
(subtract any per-outcome incentive). Fill scopes in rank order up to caps and budget. Leave money \
unallocated when no more pairs qualify; never force spend.
8. Completed comparisons: report each relevant one with both arms' primary and secondary results, spend and \
outcomes, which arms meet the limit, and what is pending. Credit a single element only when the test \
isolates it (held_fixed). Verify the treatment from the ad catalog and the played window when told to.
9. Proposed tests: one clear change, what stays fixed, a decision rule on the primary and secondary metric. \
If the request prices the test, give cost_inputs (per-arm media cost, number of arms, one-time fees) and \
code computes estimated_cost_usd, available_for_test_usd (budget left after the rollout) and fits_budget. \
If it gives a date by which the result is needed, give timing_inputs (start date, delivery days, \
reporting/settlement days, needed-by date) and code computes fits_deadline. The test is a proposal; it \
does not change allocations or unallocated_budget_usd.
10. Creative recommendations: keep, edit or make, naming the element and citing the exact copy line, \
image detail or video timestamp (mm:ss-mm:ss) from the media description and the record behind it.

# Tools

- run_allocator: re-runs the deterministic allocator with the rules you extracted (exclusions, minimum \
outcomes, value per outcome, lowered caps, shared caps, whole blocks, budget). Use it instead of doing the \
allocation by hand; the baseline in the pack used no question-specific rules.
- inspect_media: look at the actual creative. For a video, frames from a time window you choose (seconds \
from the start of the original file, e.g. the played window or the segment a test would change); for an \
image, the full image or a horizontal band (e.g. top 0-76% to see what survives a crop). Use it whenever a \
clearance, placement rule or creative recommendation depends on what viewers actually see, and cite the \
timestamp or detail you saw.
- check_allocations: validates a hand-built allocation list against budget, caps, eligibility and the \
secondary limit.
- calc: exact arithmetic. Use it for every number you state that is not already in the pack.
- submit_plan: the final answer. Code fills decision_metrics from the records for the pairs you list and \
recomputes unallocated_budget_usd; it rejects plans that break hard rules and tells you why, so fix and \
resubmit.

# Output style

Match a senior analyst's memo: short and specific. rationale: 2-4 plain sentences on how the plan fits the \
goal, budget and secondary limit, naming the decisive numbers. evidence_refs: one entry per record you \
relied on (case id for the request, scope ids, delivery ids, report ids, ad-limit ids, ab-test ids, \
video-segment ids, ad ids for creative details), each with a one-line detail stating the fact it \
supports. Only cite IDs that appear in the pack and were visible at as_of. metric_pairs: the (scope, ad) \
pairs that matter to the decision (funded ones, the ones you rejected and why, the compared arms), not \
every row.
"""

_PAIR = {"type": "string", "description": "scope_id/ad_id, written <scope_id>/<ad_id>"}

TOOLS = [
    {
        "name": "run_allocator",
        "description": "Re-run the deterministic allocator over the case's (scope, ad) pairs with extra rules from the "
                       "question. Returns ranked candidates with metrics, rejected pairs with reasons, allocations and "
                       "the unallocated amount.",
        "input_schema": {
            "type": "object",
            "properties": {
                "exclude": {"type": "array", "items": {"type": "string"},
                            "description": "ad ids, scope ids or scope_id/ad_id pairs that must not be funded, each "
                                           "for a reason you can cite"},
                "min_outcomes": {"type": "integer", "description": "minimum confirmed outcomes a pair needs"},
                "value_per_outcome": {"type": "object", "additionalProperties": {"type": "number"},
                                      "description": "net_value only: ad_id -> USD value per outcome after incentives"},
                "cap_overrides": {"type": "object", "additionalProperties": {"type": "number"},
                                  "description": "scope_id/ad_id -> lower cap in USD from the question or evidence"},
                "shared_caps": {"type": "array", "items": {"type": "object", "properties": {
                    "members": {"type": "array", "items": _PAIR}, "max_usd": {"type": "number"}},
                    "required": ["members", "max_usd"]},
                    "description": "caps shared by several pairs"},
                "whole_blocks": {"type": "object", "additionalProperties": {"type": "number"},
                                 "description": "scope_id/ad_id -> block size in USD; book whole blocks only"},
                "one_ad_per_scope": {"type": "boolean"},
                "budget": {"type": "number", "description": "budget to allocate if the question limits it below budget_usd"},
            },
        },
    },
    {
        "name": "inspect_media",
        "description": "View the actual creative of an ad in the evidence pack. Video: up to 8 frames evenly spaced "
                       "over [start_s, end_s] (seconds from the start of the original file). Image: the image, or the "
                       "band between crop_top_pct and crop_bottom_pct of its height. Returns the images plus the "
                       "matching part of the stored description.",
        "input_schema": {
            "type": "object",
            "properties": {
                "ad_id": {"type": "string"},
                "start_s": {"type": "number"}, "end_s": {"type": "number"},
                "max_frames": {"type": "integer", "minimum": 1, "maximum": 8},
                "crop_top_pct": {"type": "number", "minimum": 0, "maximum": 100},
                "crop_bottom_pct": {"type": "number", "minimum": 0, "maximum": 100},
            },
            "required": ["ad_id"],
        },
    },
    {
        "name": "check_allocations",
        "description": "Validate a hand-built allocation list (budget, scope caps, ad caps, eligibility, secondary limit, "
                       "funded evidence). Returns totals and any problems.",
        "input_schema": {
            "type": "object",
            "properties": {"allocations": {"type": "array", "items": {"type": "object", "properties": {
                "ad_variant_id": {"type": "string"}, "scope_id": {"type": "string"},
                "allocation_usd": {"type": "number"}}, "required": ["ad_variant_id", "scope_id", "allocation_usd"]}}},
            "required": ["allocations"],
        },
    },
    {
        "name": "calc",
        "description": "Evaluate arithmetic exactly: + - * / // % ** ( ) round(x, n) min max abs sum. "
                       "Write plain numbers (1250, not 1,250). Pass several labelled expressions at once.",
        "input_schema": {
            "type": "object",
            "properties": {"expressions": {"type": "object", "additionalProperties": {"type": "string"},
                                           "description": "label -> expression"}},
            "required": ["expressions"],
        },
    },
    {
        "name": "submit_plan",
        "description": "Submit the final plan. Code fills decision_metrics for metric_pairs from the records and "
                       "recomputes unallocated_budget_usd. Rejected plans come back with the problems to fix.",
        "input_schema": {
            "type": "object",
            "properties": {
                "allocations": {"type": "array", "items": {"type": "object", "properties": {
                    "ad_variant_id": {"type": "string"}, "scope_id": {"type": "string"},
                    "allocation_usd": {"type": "number"}}, "required": ["ad_variant_id", "scope_id", "allocation_usd"]}},
                "metric_pairs": {"type": "array", "items": _PAIR},
                "value_per_outcome": {"type": "object", "additionalProperties": {"type": "number"},
                                      "description": "net_value only, if not given in the request"},
                "extra_decision_metrics": {"type": "array", "items": {"type": "object"},
                                           "description": "full decision_metrics entries for pairs outside the case "
                                                          "scopes (e.g. a reference delivery), same shape as the output"},
                "creative_recommendations": {"type": "array", "items": {"type": "object", "properties": {
                    "ad_variant_id": {"type": ["string", "null"]}, "element": {"type": "string"},
                    "proposed_change": {"type": "string"}, "reference": {"type": "string"},
                    "reason": {"type": "string"}, "source_id": {"type": "string"}},
                    "required": ["ad_variant_id", "element", "proposed_change"]}},
                "comparisons": {"type": "array", "items": {"type": "object", "properties": {
                    "status": {"type": "string", "enum": ["analyzed", "proposed"]},
                    "comparison_id": {"type": ["string", "null"]},
                    "arms": {"type": "array", "items": {"type": "string"}},
                    "varied": {"type": "array", "items": {"type": "string"}},
                    "held_fixed": {"type": "array", "items": {"type": "string"}},
                    "finding": {"type": "string"}, "decision_rule": {"type": "string"},
                    "estimated_cost_usd": {"type": "number"}, "available_for_test_usd": {"type": "number"},
                    "cost_inputs": {"type": "object", "properties": {
                        "per_arm_usd": {"type": "number"}, "arms": {"type": "integer"},
                        "one_time_fees_usd": {"type": "number"}}, "required": ["per_arm_usd", "arms"]},
                    "timing_inputs": {"type": "object", "properties": {
                        "start_date": {"type": "string", "description": "YYYY-MM-DD"},
                        "delivery_days": {"type": "integer"}, "reporting_days": {"type": "integer"},
                        "needed_by": {"type": "string", "description": "YYYY-MM-DD"}},
                        "required": ["start_date", "delivery_days", "reporting_days", "needed_by"]},
                    "sample_size_note": {"type": "string"}},
                    "required": ["status", "comparison_id", "arms", "varied", "held_fixed"]}},
                "evidence_refs": {"type": "array", "items": {"type": "object", "properties": {
                    "source_id": {"type": "string"}, "detail": {"type": "string"}},
                    "required": ["source_id", "detail"]}},
                "rationale": {"type": "string"},
            },
            "required": ["allocations", "metric_pairs", "creative_recommendations", "comparisons",
                         "evidence_refs", "rationale"],
        },
    },
]

FIRST_TURN = "{context}\n\n## TASK\nAnswer the request above. Plan with the tools, then call submit_plan."
NUDGE_SUBMIT = "Call submit_plan now with your final plan."
LAST_ROUND = "This is the last round. Call submit_plan now; a rejected plan will be replaced by the engine baseline."
