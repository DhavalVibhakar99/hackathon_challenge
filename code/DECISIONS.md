# Design decisions

Each entry gives the choice, the alternatives considered, why, and the measurement behind it. Entries marked
**pending** need the planner runs on the samples, which wait on API access; they are updated when those runs exist.
Measurements are reproducible with the commands in the last section.

## 1. Split the work: code computes and checks, the model judges

**Choice.** Code (`agent/metrics.py`, `allocator.py`, `validator.py`, `plan_builder.py`) owns every number and
every hard rule: metrics per (scope, ad), report selection at `as_of`, allocation under scope caps, ad limits and
budget, the secondary-limit check, test cost and timing arithmetic, the unallocated amount, and validation. The
model (`agent/planner.py`) owns what needs reading and judgement: extracting question-specific rules, judging
creative compliance from the media it inspects, interpreting completed comparisons, designing tests, writing
creative recommendations and the rationale.

**Alternatives.** (a) Model-only plans: the model reads the records and writes the whole output. (b) Rules-only:
parse every question and limit text with patterns.

**Why.** Arithmetic or limit errors are hard failures that a reviewer can verify mechanically, so they should be
impossible by construction; free-text constraints are too varied for patterns.

**Measurement.**
- The engine alone reproduces all 37 worked allocations exactly, and 270/270 worked decision-metric entries on
  name, value, unit and status (`tests/test_core.py`, `evaluation/main.py --gold`).
- The traps the engine cannot read are common: all 792 ad-limit rows carry reason text (102 mention
  "provisional", 60 a "proposal", 36 finance "contribution" terms, 195 a clearance), and the 500 scored questions
  include 57 reference-extract questions, 40 minimum-outcome rules, 20 booking blocks, 14 priced tests and 71
  timing or second-level video conditions. 16 `net_value` requests give no value per outcome; it has to come
  from finance text in the evidence.
- The engine-only baseline on the samples: allocations 1.0, metrics 1.0, but proposed test 0.81, test-cost
  fields 0.0, creative presence 0.81, evidence precision 0.50. These are the fields the model has to supply.

## 2. The model reaches code through tools, mid-run

**Choice.** Five tools: `run_allocator` (re-run the allocator with extracted rules: exclusions, minimum outcomes,
value per outcome, lowered caps, shared caps, whole blocks, budget), `check_allocations` (validate a hand-built
split), `calc` (exact arithmetic, AST-whitelisted), `inspect_media` (frames from a chosen video window or a band
of an image), and `submit_plan`.

**Alternatives.** One-shot prompt with all numbers precomputed; letting the model write code.

**Why.** Question rules change the allocation (exclusions, blocks, shared caps), so the model has to be able to
ask for a recomputation. A fixed tool surface is auditable and cannot run arbitrary code.

**Measurement.** `tests/test_planner_offline.py` drives every tool with a scripted model. `calc` rejects
`__import__`, attribute access and huge exponents. A test caught a real `calc` bug: stripping commas broke
`round(x, 2)`. Thousands separators are now disallowed, so `max(1,234)` cannot be misread.

## 3. `submit_plan` is validated; rejected plans go back to the model

**Choice.** On submit, code fills decision metrics for the pairs the model lists (funded pairs always included),
adds the outcome and secondary reports, scope and ad limit behind each funded pair if the model did not cite them,
computes test cost (`per_arm_usd x arms + fees`), budget left after rollout, `fits_budget` and `fits_deadline`
(start + delivery days + reporting days <= needed-by), recomputes `unallocated_budget_usd`, and runs the
validator. Errors are returned as a tool error to fix. On the last round, citations that cannot be valid are
dropped. If no valid plan arrives within 8 rounds, the case falls back to the engine plan and the trace says why.

**Alternatives.** Repair silently after the fact; reject without feedback; let the model state the numbers.

**Why.** Feedback lets the model correct its own plan, keeping its reasoning consistent with the final numbers.
A deterministic fallback guarantees one valid row per case.

**Measurement.** Offline test: a made-up citation is rejected, then the fix is accepted (2 submit steps), and
the plan has no validator errors. Fallback rate per model: **pending** (reported in `evaluation/model_comparison.md`).

## 4. Evidence cutoff: future reports become dated placeholders

**Choice.** The evidence pack keeps records published after `as_of` with only their ID, event or metric and
dates, so the model can say "the uninstall report arrives on <date>" without seeing the value. The validator rejects
any citation of a record that did not exist at `as_of`. `as_of` is inclusive (`reported_on <= as_of`). An ad limit
applies when it was both reported and effective by `as_of`; the latest one wins.

**Alternatives.** Drop future records entirely (the model cannot explain why a result is pending); include them
with a flag (risk of using the value).

**Measurement.** 2,430 outcome reports are published after the earliest sample cutoff. Several questions ask
explicitly why a pending result cannot change today's booking. The validator's `as_of_leak` check fires on a
future report (unit test) and passes all 37 worked plans.

## 5. Report selection rules

**Choice.** Latest visible report for the request's `success_event`; "Qualification review still open" (count
null) is pending; signed or final reconciliations supersede; "operational dashboard export" and "dashboard
placeholder" rows are not decision-grade; secondary rates come from numerator/denominator, pooled across the
pair's deliveries. A pair is fundable only with confirmed primary and a confirmed, passing secondary.

**Measurement.** These rules reproduce every worked metric (270/270) and allocation (37/37).

## 6. Rounds and the Message Batches API

**Choice.** The tool loop runs in rounds. Each round collects the next request of every active case. In batch mode
they go out as one Message Batch (50% price); in sync mode, as parallel calls. Every request is cached on disk
under a hash of its full parameters, so a re-run is free and returns the same result. A batch manifest is written
so an interrupted run can resume.

**Alternatives.** Sync calls only (full price, simpler); flattening the tool loop into one batchable request
(no mid-run tools).

**Why.** Batches are single-shot, so a tool loop can only use them round by round. Rounds keep the mid-run tools
that decision 2 needs.

**Measurement.** Offline test with a fake batch client: results matched by `custom_id` in reverse order,
failures resent alone on the next call, successes served from cache, batch cost logged at 50%. Wall-clock per
round and real batch savings: **pending**.

## 7. Creative compliance from the actual media

**Choice.** `inspect_media` returns frames the planner model sees itself: up to 8 frames spaced over a window of
the original video, in seconds from its start, or an image band. The model picks the window, typically the played
portion (bounds from `video_segments`, shown as `played_window_ms` in the pack) or the segment a test would change.
Cached Haiku descriptions (`agent/media.py`) give a timeline to orient the choice; the decision rests on the frames.

**Alternatives.** Descriptions only (cheaper, but the decision rests on a second model's summary); sending every
frame of every video (28 videos, 564 s total: too many tokens).

**Why.** Clearances depend on details such as a visible order-ahead message within a 4-second slot, or what
survives a crop to the top 76% of an image. The deciding model should see those pixels.

**Measurement.** Frame extraction and band crops are verified on real assets. The share of cases where inspection
changed the decision is **pending** (counted from traces).

## 8. Planner model per case, chosen by measurement

**Choice.** The model is configurable per run (`--model`) and per case (`--model-by-case` or
`PLANNER_MODEL_BY_CASE`). `evaluation/compare_models.py` runs the 37 samples on Haiku 5.5, Sonnet 5.5 and Opus 5.5
and reports per-field agreement, verdicts, tokens and cost.

**Default until measured.** Sonnet 5.5 ($2/$10 per MTok) for the planner, Haiku 5.5 for media descriptions,
Sonnet 5.5 for the judge. **Pending**: the comparison decides the final planner model, and whether hard case
types are routed to Opus.

## 9. Request settings for the 5.5 models

**Choice.** No `temperature` or other sampling parameters; adaptive thinking (the default); `effort` set
explicitly (`PLANNER_EFFORT`, default `medium`); `max_tokens` 16000, doubled on a `max_tokens` stop up to 64000.
Forced `tool_choice` is not used: the prompt asks for `submit_plan`, and the loop nudges the model when it ends a
turn without one.

**Why.** The 5.5 models reject sampling parameters and forced tool choice with a 400. Determinism comes from the
response cache, not from temperature 0.

## 10. Prompt layout for caching

**Choice.** A byte-stable system prompt and tool list form the shared prefix. The case evidence pack is the first
user message. Top-level automatic `cache_control` caches the growing conversation across rounds.

**Measurement.** Evidence pack size: median ~10.5k characters (~3k tokens) on the scored set; sample packs average
~30k characters. Cache-read share per round: **pending** (from `usage.jsonl`).

## 11. Evaluator: rule checks, LLM judge, agreement with the worked plans

**Choice.** `evaluation/main.py` gives one verdict per case. FAIL means a hard rule broke (schema, budget,
eligibility, caps, secondary limit, citation not available at `as_of`) or the judge found a major error. WARN
means a soft check fired, the judge found a minor issue, or on samples the allocation differs from the worked
plan. PASS means none of these. `evaluation/judge.py` (Sonnet 5.5 by default) reviews evidence, reasoning and
decision with the evidence pack, the plan and the rule results, and never sees the worked answers.
`evaluation/agreement.py` scores 13 fields against `sample_output.csv`.

**Alternatives.** Judge-only (not reproducible, misses arithmetic); agreement-only (only 37 cases, and penalizes
valid alternative wording).

**Measurement.** The evaluator gives 36/37 PASS on the worked plans themselves, so the rules are not stricter than
the reference. The one WARN: a worked plan does not cite its funded scope. Validator mutation tests: over-budget,
unreconciled unallocated, ad cap, secondary-limit failure, foreign scope, peer ad, `as_of` leak, made-up ID, wrong
`meets_limit` and wrong `fits_budget` are each caught. Judge agreement with the rule checks and the worked plans:
**pending**.

## 12. Guard against fitting the code to the samples

**Choice.** `tests/test_no_answers_in_code.py` fails if any source file under `code/` names a dataset record (any
`case_`, `scope_`, `ad_`, `delivery_`, report, limit, test, arm or segment ID), contains a sentence from the
worked answers' free text, or if agent code refers to `sample_output`. Tests pick fixtures by property, for
example "a pair with an active ad cap below its scope cap", not by ID.

**Measurement.** The scan covers every `.py` and `.md` file under `code/` except generated outputs; it checks
over 100 worked-answer sentences. All tests pass.

## 13. Evidence refs: model-selected, code-completed

**Choice.** The model cites what its claims rely on. Code adds only the records behind funded pairs if they are
missing, plus the request.

**Why.** Citing every record inflates the list. The baseline, which cites every pair's reports, has 0.95 recall
but 0.50 precision against the worked plans.

## How to reproduce

```bash
.venv/bin/python -m unittest discover -s code/tests
.venv/bin/python code/main.py --mode baseline --requests dataset/sample_marketing_requests.csv --run samples-baseline
.venv/bin/python code/evaluation/main.py --requests dataset/sample_marketing_requests.csv --output code/runs/samples-baseline/output.csv --gold dataset/sample_output.csv --out-dir code/runs/samples-baseline/evaluation
.venv/bin/python code/evaluation/compare_models.py --batch --judge      # needs CAMPAIGN_AGENT_API_KEY in .env
```
