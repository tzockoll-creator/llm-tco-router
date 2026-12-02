"""Pure-Python deterministic Promptfoo quality assertion module."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List

_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[-+]?\s*\$?\s*|\$\s*[-+]?\s*)(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
)


def _normalize_label(text: str) -> str:
    """Normalize a short label response for case-insensitive exact comparison."""
    cleaned = (text or "").strip()
    # Strip surrounding quotes/backticks repeatedly
    while len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"', "`"):
        cleaned = cleaned[1:-1].strip()
    # Strip trailing period if model appended punctuation
    if cleaned.endswith("."):
        cleaned = cleaned[:-1].strip()
    return cleaned.lower()


def _assert_exact_label(output: str, test_vars: Dict[str, Any]) -> Dict[str, Any]:
    expected_raw = test_vars.get("expected")
    if expected_raw is None:
        return {"pass": False, "score": 0.0, "reason": "Test var 'expected' is missing for exact_label"}

    actual_norm = _normalize_label(output)
    expected_norm = _normalize_label(str(expected_raw))

    if actual_norm == expected_norm:
        return {"pass": True, "score": 1.0, "reason": f"Exact label matched '{expected_raw}'"}
    return {
        "pass": False,
        "score": 0.0,
        "reason": f"Label mismatch: expected '{expected_raw}', got '{output.strip()}'",
    }


def _values_match(actual: Any, expected: Any, tolerance: float) -> bool:
    if expected is None:
        return actual is None
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, (int, float)):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return False
        return abs(float(actual) - float(expected)) <= (tolerance + 1e-9)
    if isinstance(expected, str):
        return isinstance(actual, str) and actual.strip().lower() == expected.strip().lower()
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(_values_match(a, e, tolerance) for a, e in zip(actual, expected))
    return actual == expected


def _assert_json_schema(output: str, test_vars: Dict[str, Any]) -> Dict[str, Any]:
    stripped = (output or "").strip()
    if not stripped:
        return {"pass": False, "score": 0.0, "reason": "Empty output for json_schema assertion"}

    if stripped.startswith("```") or stripped.endswith("```"):
        return {
            "pass": False,
            "score": 0.0,
            "reason": "Output wrapped in markdown fences instead of raw JSON",
        }

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return {"pass": False, "score": 0.0, "reason": f"Invalid JSON: {exc}"}

    if not isinstance(parsed, dict):
        return {
            "pass": False,
            "score": 0.0,
            "reason": f"Expected JSON object, got {type(parsed).__name__}",
        }

    required_keys: List[str] = test_vars.get("required_keys") or []
    missing_keys = [k for k in required_keys if k not in parsed]
    if missing_keys:
        return {
            "pass": False,
            "score": 0.0,
            "reason": f"Missing required JSON keys: {missing_keys}",
        }

    expected_values: Dict[str, Any] = test_vars.get("expected_values") or {}
    tolerance = float(test_vars.get("tolerance", 0.01))
    mismatches: List[str] = []

    for key, exp_val in expected_values.items():
        if key not in parsed:
            mismatches.append(f"'{key}': missing (expected {exp_val!r})")
            continue
        act_val = parsed[key]
        if not _values_match(act_val, exp_val, tolerance):
            mismatches.append(f"'{key}': expected {exp_val!r}, got {act_val!r}")

    if mismatches:
        return {
            "pass": False,
            "score": 0.0,
            "reason": "JSON value mismatches: " + "; ".join(mismatches),
        }

    return {"pass": True, "score": 1.0, "reason": "Valid JSON matching all required keys and values"}


def _extract_final_number(output: str) -> float | None:
    """Extract the last numeric value from model output (handles $, commas, %, signs)."""
    matches = _NUMBER_RE.findall(output or "")
    if not matches:
        return None
    raw = matches[-1]
    cleaned = raw.replace("$", "").replace(",", "").replace("%", "").replace(" ", "")
    try:
        val = float(cleaned)
    except ValueError:
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return val


def _assert_numeric_tolerance(output: str, test_vars: Dict[str, Any]) -> Dict[str, Any]:
    expected_raw = test_vars.get("expected")
    if expected_raw is None:
        return {
            "pass": False,
            "score": 0.0,
            "reason": "Test var 'expected' is missing for numeric_tolerance",
        }

    expected = float(expected_raw)
    tolerance = float(test_vars.get("tolerance", 0.01))
    extracted = _extract_final_number(output)

    if extracted is None:
        return {
            "pass": False,
            "score": 0.0,
            "reason": f"Could not extract any numeric value from output: '{(output or '').strip()[:120]}'",
        }

    diff = abs(extracted - expected)
    if diff <= (tolerance + 1e-9):
        return {
            "pass": True,
            "score": 1.0,
            "reason": f"Extracted {extracted} matches expected {expected} within tolerance {tolerance}",
        }
    return {
        "pass": False,
        "score": 0.0,
        "reason": f"Numeric mismatch: extracted {extracted}, expected {expected} (diff={diff:.4f} > {tolerance})",
    }


def get_assert(output: str, context: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Promptfoo deterministic Python assertion entrypoint."""
    test_vars = (context or {}).get("vars", {}) or {}
    mode = test_vars.get("assert_mode")

    if mode == "exact_label":
        return _assert_exact_label(output, test_vars)
    if mode == "json_schema":
        return _assert_json_schema(output, test_vars)
    if mode == "numeric_tolerance":
        return _assert_numeric_tolerance(output, test_vars)

    return {
        "pass": False,
        "score": 0.0,
        "reason": f"Unsupported or missing assert_mode: {mode!r}",
    }
