"""
observability.py

Same proven pattern as Adherence Sentinel's observability layer - reused
deliberately, not rebuilt from scratch. Wraps every LLM call and guarantees
a log entry (success or failure) is written, including for SUPPRESSED
alerts - this is the accountability mechanism our whole design is built
around: every decision, including "don't surface this," gets a permanent,
auditable record.
"""
import json
import time
import os
from datetime import datetime, timezone
from contextlib import contextmanager

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_PATH = os.path.join(REPO_ROOT, "logs", "pipeline_runs.jsonl")

PRICING_PER_MILLION_TOKENS = {
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
}


def estimate_cost_usd(model, input_tokens, output_tokens):
    rates = PRICING_PER_MILLION_TOKENS.get(model)
    if not rates:
        return 0.0
    return round(
        (input_tokens / 1_000_000) * rates["input"]
        + (output_tokens / 1_000_000) * rates["output"], 6
    )


@contextmanager
def log_run(step_name, alert_id, drug_pair, model=None, extra=None):
    """extra: dict of additional fields to log (e.g. relevance_score,
    retrieval_method, suppressed) - lets us log rich context per decision,
    not just success/failure."""
    run = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "step": step_name,
        "alert_id": alert_id,
        "drug_pair": drug_pair,
        "model": model,
        "input_tokens": 0,
        "output_tokens": 0,
        "status": "unknown",
        "error": None,
    }
    if extra:
        run.update(extra)

    start = time.monotonic()
    try:
        yield run
        if run["status"] == "unknown":
            run["status"] = "success"
    except Exception as e:
        run["status"] = "failed"
        run["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        run["latency_ms"] = round((time.monotonic() - start) * 1000, 1)
        run["cost_usd"] = estimate_cost_usd(run.get("model"), run["input_tokens"], run["output_tokens"])
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(run) + "\n")


def load_runs():
    if not os.path.exists(LOG_PATH):
        return []
    with open(LOG_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]
