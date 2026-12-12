"""Anthropic client for the campaign agent.

* Credentials: ``CAMPAIGN_AGENT_API_KEY`` read from the repo-root ``.env`` (python-dotenv).
* Backend: ``LLM_BACKEND=api`` (live Messages / Message Batches API) or ``LLM_BACKEND=cache``
  (replay only: any cache miss raises, so tests and re-scoring never spend tokens).
* Every request is cached on disk under a hash of its full parameters, so a re-run with the
  same prompt and model is free and deterministic.
* ``call`` sends one request; ``batch_call`` sends many requests as one Message Batch
  (50% token price), polls until it ends and caches each result by ``custom_id``.
* The planner model is chosen per case: ``planner_model(case_id)`` reads, in order,
  an explicit override, ``PLANNER_MODEL_BY_CASE`` (JSON map or path to a JSON file) and
  ``PLANNER_MODEL``.
* Usage (input, output, cache-read, cache-write tokens, batch flag) is appended to
  ``code/runs/usage.jsonl`` tagged with the run id, for ``evaluation/usage_report.md``.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CODE_DIR.parent

try:  # .env at the repo root; real environment variables win.
    from dotenv import load_dotenv
    load_dotenv(REPO_DIR / ".env", override=False)
except ImportError:  # pragma: no cover - dependency listed in requirements.txt
    pass

CACHE_DIR = Path(os.environ.get("AGENT_CACHE_DIR", CODE_DIR / "cache" / "llm"))
USAGE_LOG = Path(os.environ.get("AGENT_USAGE_LOG", CODE_DIR / "runs" / "usage.jsonl"))
BATCH_DIR = Path(os.environ.get("AGENT_BATCH_DIR", CODE_DIR / "runs" / "batches"))

LLM_BACKEND = os.environ.get("LLM_BACKEND", "api").strip().lower()
PLANNER_MODEL = os.environ.get("PLANNER_MODEL", "claude-sonnet-5-5")
FAST_MODEL = os.environ.get("FAST_MODEL", "claude-haiku-5-5")
DEFAULT_EFFORT = os.environ.get("PLANNER_EFFORT", "medium")
RUN_ID = os.environ.get("AGENT_RUN_ID", "dev")

# USD per million tokens: (input, output, cache read, cache write 5m).
# Batch requests are billed at 50% of these. Update if list prices change.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}
BATCH_DISCOUNT = 0.5

_lock = threading.Lock()
_client = None


# --------------------------------------------------------------------------- config
def set_run_id(run_id: str):
    global RUN_ID
    RUN_ID = run_id


def _model_overrides() -> dict:
    raw = os.environ.get("PLANNER_MODEL_BY_CASE", "").strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        return json.loads(raw)
    return json.loads(Path(raw).read_text(encoding="utf-8"))


def planner_model(case_id: str | None = None, override: str | None = None) -> str:
    """Model for one case's planner: explicit override > per-case map > PLANNER_MODEL."""
    if override:
        return override
    if case_id:
        m = _model_overrides().get(case_id)
        if m:
            return m
    return PLANNER_MODEL


def api_key() -> str | None:
    return os.environ.get("CAMPAIGN_AGENT_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")


def client():
    global _client
    if LLM_BACKEND != "api":
        raise RuntimeError(f"LLM_BACKEND={LLM_BACKEND!r} does not allow live calls (cache miss).")
    if _client is None:
        import anthropic
        key = api_key()
        if not key:
            raise RuntimeError("Set CAMPAIGN_AGENT_API_KEY in .env to run the LLM steps.")
        kwargs = dict(api_key=key, max_retries=6, timeout=600)
        base = os.environ.get("CAMPAIGN_AGENT_BASE_URL")
        if base:
            kwargs["base_url"] = base
        _client = anthropic.Anthropic(**kwargs)
    return _client


# --------------------------------------------------------------------------- params
def build_params(messages: list, system=None, model: str | None = None, max_tokens: int = 16000,
                 tools: list | None = None, effort: str | None = None, cache: bool = True) -> dict:
    """Messages API parameters. No sampling parameters (rejected on the 5.5 models);
    thinking stays adaptive by default; effort controls depth and spend."""
    params = {"model": model or PLANNER_MODEL, "max_tokens": max_tokens, "messages": messages}
    if system:
        params["system"] = system
    if tools:
        params["tools"] = tools
    eff = effort or DEFAULT_EFFORT
    if eff:
        params["output_config"] = {"effort": eff}
    if cache:  # automatic prompt caching of the longest stable prefix
        params["cache_control"] = {"type": "ephemeral"}
    return params


def cache_key(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:32]


def _cache_path(k: str) -> Path:
    return CACHE_DIR / f"{k}.json"


def _cache_get(params: dict):
    p = _cache_path(cache_key(params))
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _cache_put(params: dict, msg: dict):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = _cache_path(cache_key(params))
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(msg), encoding="utf-8")
    tmp.replace(p)


def _norm_usage(u: dict | None) -> dict:
    u = u or {}
    return {"input_tokens": u.get("input_tokens") or 0, "output_tokens": u.get("output_tokens") or 0,
            "cache_read_input_tokens": u.get("cache_read_input_tokens") or 0,
            "cache_creation_input_tokens": u.get("cache_creation_input_tokens") or 0}


def cost_usd(model: str, usage: dict, batch: bool = False) -> float:
    pin, pout, pread, pwrite = PRICES.get(model, (0, 0, 0, 0))
    u = _norm_usage(usage)
    c = (u["input_tokens"] * pin + u["output_tokens"] * pout + u["cache_read_input_tokens"] * pread
         + u["cache_creation_input_tokens"] * pwrite) / 1e6
    return c * (BATCH_DISCOUNT if batch else 1.0)


def _log_usage(model: str, usage: dict, tag: str, case_id: str | None, cached: bool, batch: bool):
    USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
    u = _norm_usage(usage)
    rec = {"ts": time.time(), "run_id": RUN_ID, "model": model, "tag": tag, "case_id": case_id,
           "cached": cached, "batch": batch, **u,
           "cost_usd": 0.0 if cached else round(cost_usd(model, u, batch), 9)}
    with _lock, open(USAGE_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


# --------------------------------------------------------------------------- single call
def call(messages: list, system=None, model: str | None = None, max_tokens: int = 16000, tools: list | None = None,
         effort: str | None = None, tag: str = "", case_id: str | None = None, use_cache: bool = True) -> dict:
    """One Messages API request; returns the message as a dict. Cached by full params."""
    params = build_params(messages, system, model, max_tokens, tools, effort)
    if use_cache:
        hit = _cache_get(params)
        if hit is not None:
            _log_usage(params["model"], hit.get("usage"), tag, case_id, cached=True, batch=hit.get("_batch", False))
            return hit
    resp = client().messages.create(**params)
    msg = resp.model_dump(mode="json", exclude_none=True)
    msg["usage"] = _norm_usage(msg.get("usage"))
    _cache_put(params, msg)
    _log_usage(params["model"], msg["usage"], tag, case_id, cached=False, batch=False)
    return msg


# --------------------------------------------------------------------------- batches
class BatchItem:
    """One request in a batch. ``custom_id`` must be unique in the batch (<=64 chars,
    [a-zA-Z0-9_-]); results are matched by it, never by position."""

    def __init__(self, custom_id: str, params: dict, tag: str = "", case_id: str | None = None):
        self.custom_id, self.params, self.tag, self.case_id = custom_id, params, tag, case_id


def batch_call(items: list[BatchItem], poll_seconds: int = 30, max_wait_seconds: int = 24 * 3600,
               use_cache: bool = True, label: str = "batch", on_poll=None) -> dict[str, dict]:
    """Send every uncached item as one Message Batch, wait for it, cache and return
    ``{custom_id: message_dict}``. Failed items map to ``{"error": ...}``; callers may retry
    them with ``call``. A batch id is written to code/runs/batches/ so an interrupted run
    can resume with ``resume_batch``."""
    ids = [it.custom_id for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate custom_id in batch")
    out, todo = {}, []
    for it in items:
        hit = _cache_get(it.params) if use_cache else None
        if hit is not None:
            _log_usage(it.params["model"], hit.get("usage"), it.tag, it.case_id, cached=True, batch=hit.get("_batch", False))
            out[it.custom_id] = hit
        else:
            todo.append(it)
    if not todo:
        return out
    c = client()
    batch = c.messages.batches.create(requests=[{"custom_id": it.custom_id, "params": it.params} for it in todo])
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    manifest = BATCH_DIR / f"{label}-{batch.id}.json"
    manifest.write_text(json.dumps({"batch_id": batch.id, "run_id": RUN_ID, "created": time.time(),
                                    "items": [{"custom_id": it.custom_id, "tag": it.tag, "case_id": it.case_id,
                                               "key": cache_key(it.params)} for it in todo]}), encoding="utf-8")
    out.update(_collect(batch.id, todo, poll_seconds, max_wait_seconds, on_poll))
    return out


def resume_batch(batch_id: str, items: list[BatchItem], poll_seconds: int = 30, max_wait_seconds: int = 24 * 3600,
                 on_poll=None) -> dict[str, dict]:
    """Collect an already-submitted batch (same items as were sent)."""
    return _collect(batch_id, items, poll_seconds, max_wait_seconds, on_poll)


def _collect(batch_id: str, todo: list[BatchItem], poll_seconds: int, max_wait_seconds: int, on_poll) -> dict:
    c = client()
    t0 = time.time()
    while True:
        b = c.messages.batches.retrieve(batch_id)
        if on_poll:
            on_poll(b)
        if b.processing_status == "ended":
            break
        if time.time() - t0 > max_wait_seconds:
            raise TimeoutError(f"batch {batch_id} still {b.processing_status} after {max_wait_seconds}s")
        time.sleep(poll_seconds)
    by_id = {it.custom_id: it for it in todo}
    out = {}
    for r in c.messages.batches.results(batch_id):
        it = by_id.get(r.custom_id)
        if it is None:
            continue
        if r.result.type == "succeeded":
            msg = r.result.message.model_dump(mode="json", exclude_none=True)
            msg["usage"] = _norm_usage(msg.get("usage"))
            msg["_batch"] = True
            _cache_put(it.params, msg)
            _log_usage(it.params["model"], msg["usage"], it.tag, it.case_id, cached=False, batch=True)
            out[it.custom_id] = msg
        else:
            err = getattr(r.result, "error", None)
            out[it.custom_id] = {"error": r.result.type,
                                 "detail": err.model_dump(mode="json") if hasattr(err, "model_dump") else str(err)}
    for cid in by_id:
        out.setdefault(cid, {"error": "missing_result"})
    return out


# --------------------------------------------------------------------------- helpers
def text_of(msg: dict) -> str:
    return "".join(b.get("text", "") for b in msg.get("content", []) if b.get("type") == "text")


def tool_uses(msg: dict) -> list[dict]:
    return [b for b in msg.get("content", []) if b.get("type") == "tool_use"]


def parse_json(text: str):
    """Extract the first JSON object/array from model text."""
    t = text.strip()
    if "```" in t:
        parts = t.split("```")
        for p in parts[1::2]:
            p = p.split("\n", 1)[1] if p.lower().startswith("json") else p
            try:
                return json.loads(p)
            except Exception:
                pass
    for opener, closer in (("{", "}"), ("[", "]")):
        s, e = t.find(opener), t.rfind(closer)
        if s != -1 and e > s:
            try:
                return json.loads(t[s:e + 1])
            except Exception:
                continue
    raise ValueError("no JSON found in model output")
