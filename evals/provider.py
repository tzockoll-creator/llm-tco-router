"""Promptfoo custom Python provider wrapping src.runner.run_lane."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

# Ensure repository root is importable regardless of Promptfoo's working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runner import run_lane


def call_api(
    prompt: str,
    options: Dict[str, Any] | None = None,
    context: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Promptfoo provider entrypoint.

    Args:
        prompt: Rendered prompt text from Promptfoo.
        options: Provider config dict from promptfooconfig.yaml (expects options['config']['lane']).
        context: Promptfoo evaluation context containing test case vars.

    Returns:
        Promptfoo response payload with output, tokenUsage, cost, and metadata.
    """
    opts = options or {}
    config = opts.get("config", {}) or {}
    lane = config.get("lane")
    if not lane:
        raise ValueError("Provider config must specify 'lane' (always_budget | always_frontier | smart_router)")

    ctx_vars = (context or {}).get("vars", {}) or {}
    expected_schema = ctx_vars.get("expected_schema")

    result = run_lane(
        prompt=prompt,
        lane=lane,
        expected_schema=expected_schema,
    )

    input_tokens = int(result["input_tokens"])
    output_tokens = int(result["output_tokens"])

    return {
        "output": result["output"],
        "tokenUsage": {
            "total": input_tokens + output_tokens,
            "prompt": input_tokens,
            "completion": output_tokens,
        },
        "cost": result["cost_usd"],
        "metadata": {
            "model_used": result["model_used"],
            "route_decision": result["route_decision"],
            "escalated": result["escalated"],
            "latency_ms": result["latency_ms"],
        },
    }
