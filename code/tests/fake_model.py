"""Scripted stand-in for the planner model (offline tests)."""
import json

def make_fake():
    state = {"n": 0, "allocs": None}
    def fake_call(messages, system=None, model=None, max_tokens=16000, tools=None, effort=None, tag="", case_id=None, use_cache=True):
        state["n"] += 1
        if state["n"] == 1:
            vids = [json.loads(l)["ad_id"] for l in messages[0]["content"].splitlines() if '"media_path":"media/' in l and ".mp4" in l]
            uses = [{"type": "tool_use", "id": "t1", "name": "run_allocator", "input": {}},
                    {"type": "tool_use", "id": "t3", "name": "calc", "input": {"expressions": {"x": "180-55-110", "bad": "__import__('os')"}}}]
            if vids:
                uses.append({"type": "tool_use", "id": "t2", "name": "inspect_media", "input": {"ad_id": vids[0], "start_s": 3, "end_s": 4, "max_frames": 2}})
            return {"content": [{"type": "text", "text": "checking"}] + uses, "stop_reason": "tool_use", "usage": {"input_tokens": 10, "output_tokens": 5}}
        if state["allocs"] is None:
            tr = [b for b in messages[-1]["content"] if b.get("type") == "tool_result" and b["tool_use_id"] == "t1"][0]
            al = json.loads(tr["content"])["allocations"]
            state["allocs"] = [{"scope_id": a["pair"].split("/")[0], "ad_variant_id": a["pair"].split("/")[1], "allocation_usd": a["allocation_usd"]} for a in al]
        refs = [{"source_id": "outcome-report_" + "9" * 7, "detail": "made up"}] if state["n"] == 2 else []
        return {"content": [{"type": "tool_use", "id": f"s{state['n']}", "name": "submit_plan", "input": {
            "allocations": state["allocs"], "metric_pairs": [f"{a['scope_id']}/{a['ad_variant_id']}" for a in state["allocs"]],
            "creative_recommendations": [],
            "comparisons": [{"status": "proposed", "comparison_id": None, "arms": ["a", "b"], "varied": ["opening"], "held_fixed": ["audience"],
                             "decision_rule": "switch if cheaper and passes", "cost_inputs": {"per_arm_usd": 5, "arms": 2, "one_time_fees_usd": 3},
                             "timing_inputs": {"start_date": "2000-01-01", "delivery_days": 3, "reporting_days": 7, "needed_by": "2000-01-09"}}],
            "evidence_refs": refs, "rationale": "test plan"}}], "stop_reason": "tool_use", "usage": {"input_tokens": 10, "output_tokens": 5}}
    return fake_call
