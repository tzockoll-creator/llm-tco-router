"""Model pricing catalog and realized USD cost calculation helpers."""

from __future__ import annotations

from typing import Dict

# Rates in USD per 1,000,000 tokens
PRICING_CATALOG: Dict[str, Dict[str, float]] = {
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},
    "gemini-4-hydrogen": {"input": 1.50, "output": 7.50},
    "gemini-4-carbon": {"input": 4.00, "output": 20.00},
}


def normalize_model_name(model: str) -> str:
    """Normalize a Gemini model identifier (strips whitespace and optional 'models/' prefix)."""
    cleaned = model.strip()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    return cleaned


def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Calculate realized USD cost for a model call given token counts.

    Args:
        model: Model identifier present in PRICING_CATALOG.
        input_tokens: Non-negative prompt/input token count.
        output_tokens: Non-negative completion/output (including thinking) token count.

    Returns:
        Realized cost in USD as a float.

    Raises:
        ValueError: If model is unknown or token counts are negative.
    """
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError(
            f"Token counts must be non-negative, got input={input_tokens}, output={output_tokens}"
        )

    normalized = normalize_model_name(model)
    if normalized not in PRICING_CATALOG:
        known = ", ".join(sorted(PRICING_CATALOG.keys()))
        raise ValueError(
            f"Unknown model '{model}' in pricing catalog. Supported models: {known}"
        )

    rates = PRICING_CATALOG[normalized]
    input_cost = (input_tokens / 1_000_000.0) * rates["input"]
    output_cost = (output_tokens / 1_000_000.0) * rates["output"]
    return input_cost + output_cost
