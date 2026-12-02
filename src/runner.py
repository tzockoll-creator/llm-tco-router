"""Unified execution runner supporting always_budget, always_frontier, and smart_router lanes."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv

from src.pricing import calculate_cost
from src.router import CLASSIFIER_MODEL_DEFAULT, InvokeFn, LLMCallResult, route_and_execute

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")
load_dotenv()

VALID_LANES = {"always_budget", "always_frontier", "smart_router"}

_CLIENT: Any = None


def _get_genai_client() -> Any:
    """Lazily initialize and cache the google-genai Client."""
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your .env file or environment variables."
        )

    from google import genai

    _CLIENT = genai.Client(api_key=api_key)
    return _CLIENT


def _call_gemini(model: str, prompt: str) -> LLMCallResult:
    """Invoke a Gemini model via google-genai without deprecated sampling parameters."""
    client = _get_genai_client()
    start = time.perf_counter()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
    )
    latency_ms = (time.perf_counter() - start) * 1000.0

    output_text = (getattr(response, "text", None) or "").strip()
    usage = getattr(response, "usage_metadata", None)

    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    candidates_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    thoughts_tokens = int(getattr(usage, "thoughts_token_count", 0) or 0)
    output_tokens = candidates_tokens + thoughts_tokens

    cost_usd = calculate_cost(model, input_tokens, output_tokens)

    return LLMCallResult(
        output=output_text,
        model_used=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=round(latency_ms, 2),
        cost_usd=cost_usd,
    )


def run_lane(
    prompt: str,
    lane: str,
    expected_schema: Any = None,
    *,
    invoke_fn: Optional[InvokeFn] = None,
) -> Dict[str, Any]:
    """Run a prompt through one of the three benchmark lanes.

    Args:
        prompt: The user prompt to execute.
        lane: One of 'always_budget', 'always_frontier', or 'smart_router'.
        expected_schema: Optional Pydantic BaseModel subclass or structural schema dict
            used for deterministic cascade validation in 'smart_router'.
        invoke_fn: Optional callable(model, prompt) -> LLMCallResult for offline mocking/testing.

    Returns:
        Dict with keys: output, model_used, route_decision, escalated,
        latency_ms, input_tokens, output_tokens, cost_usd.
    """
    if lane not in VALID_LANES:
        raise ValueError(
            f"Unsupported lane '{lane}'. Expected one of: {', '.join(sorted(VALID_LANES))}"
        )

    budget_model = os.getenv("BUDGET_MODEL", "gemini-3.5-flash-lite")
    frontier_model = os.getenv("FRONTIER_MODEL", "gemini-4-carbon")
    classifier_model = os.getenv("CLASSIFIER_MODEL", CLASSIFIER_MODEL_DEFAULT)
    caller: InvokeFn = invoke_fn if invoke_fn is not None else _call_gemini

    if lane == "always_budget":
        res = caller(budget_model, prompt)
        return {
            "output": res.output,
            "model_used": res.model_used,
            "route_decision": "BUDGET",
            "escalated": False,
            "latency_ms": round(res.latency_ms, 2),
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "cost_usd": round(res.cost_usd, 8),
        }

    if lane == "always_frontier":
        res = caller(frontier_model, prompt)
        return {
            "output": res.output,
            "model_used": res.model_used,
            "route_decision": "FRONTIER",
            "escalated": False,
            "latency_ms": round(res.latency_ms, 2),
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "cost_usd": round(res.cost_usd, 8),
        }

    return route_and_execute(
        prompt=prompt,
        invoke_fn=caller,
        budget_model=budget_model,
        frontier_model=frontier_model,
        expected_schema=expected_schema,
        classifier_model=classifier_model,
    )
