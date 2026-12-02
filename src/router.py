"""Two-tier prompt complexity router with deterministic validation and cascade fallback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple, Type, Union

from pydantic import BaseModel, ConfigDict, ValidationError, create_model, field_validator

CLASSIFIER_MODEL_DEFAULT = "gemini-3.5-flash-lite"

_CLASSIFIER_PROMPT_TEMPLATE = (
    "You are an LLM traffic router. Classify the user task below as SIMPLE or COMPLEX.\n"
    "- SIMPLE: single-label classification, sentiment/intent tagging, ticket routing, "
    "simple entity or structured JSON extraction from text, basic formatting.\n"
    "- COMPLEX: multi-step financial math, proration, contract or policy precedence "
    "conflicts, multi-rule constraints, edge-case reasoning traps.\n"
    "Respond with ONLY one word: SIMPLE or COMPLEX.\n\n"
    "TASK:\n{prompt}"
)

_COMPLEX_KEYWORDS_RE = re.compile(
    r"\b("
    r"prorat\w*|pro[- ]rata|supersedes?|order of precedence|precedence|conflict\w*|"
    r"sla credit|asc\s*606|deferred revenue|"
    r"net revenue retention|nrr|cac payback|clawback|accelerator|"
    r"cpi|uplift|amortiz\w*|compound\w*|reconcil\w*|multi[- ]?step|"
    r"early[- ]payment|2/10\s*net\s*30|overage|graduated\b|minimum commit|"
    r"breach notification|non[- ]cumulative"
    r")\b",
    re.IGNORECASE,
)

_CALC_VERB_RE = re.compile(
    r"\b(calculate|compute|determine the exact|solve for|what is the net|total owed|final balance|resolve the contract)\b",
    re.IGNORECASE,
)

_SIMPLE_INTENT_RE = re.compile(
    r"\b("
    r"classify|categorize|route this|ticket routing|sentiment|intent|"
    r"tag the|assign the|respond with only the|"
    r"extract the (?:\S+\s+){0,2}(?:account id|currency code|iso currency|product sku|sku|department)"
    r")\b",
    re.IGNORECASE,
)

_JSON_DEMAND_RE = re.compile(r"\b(valid json|json object)\b", re.IGNORECASE)

_NULL_SENTINELS = {"n/a", "na", "null", "none", "missing", "unknown", "nil", ""}


@dataclass
class LLMCallResult:
    """Normalized result returned by a single underlying LLM invocation."""

    output: str
    model_used: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float


InvokeFn = Callable[[str, str], LLMCallResult]


def heuristic_classify(prompt: str) -> Optional[str]:
    """Classify obvious SIMPLE or COMPLEX prompts using fast deterministic heuristics.

    Returns:
        'COMPLEX', 'SIMPLE', or None when ambiguous (requiring the LLM classifier).
    """
    text = prompt.strip()
    lower = text.lower()
    is_json_extraction = bool(_JSON_DEMAND_RE.search(lower))
    has_calc_or_conflict = bool(_CALC_VERB_RE.search(text)) or bool(
        re.search(r"\b(supersedes?|precedence|conflict\w*)\b", text, re.IGNORECASE)
    )

    # 1. Pure structured JSON extraction without multi-step math/conflicts -> let lightweight LLM classify.
    if is_json_extraction and not has_calc_or_conflict:
        return None

    # 2. Strong COMPLEX markers: financial math, policy precedence conflicts, reasoning traps.
    if _COMPLEX_KEYWORDS_RE.search(text) and (has_calc_or_conflict or not _SIMPLE_INTENT_RE.search(text)):
        return "COMPLEX"

    # Multi-constraint quantitative prompt heuristic
    numeric_tokens = re.findall(r"(?:\$\s?\d[\d,]*(?:\.\d+)?|\d+(?:\.\d+)?%)", text)
    if len(numeric_tokens) >= 3 and _CALC_VERB_RE.search(text):
        return "COMPLEX"

    # 3. Strong SIMPLE markers: short single-label classification/routing/extraction without JSON/math.
    if (
        len(text) <= 750
        and _SIMPLE_INTENT_RE.search(text)
        and not is_json_extraction
        and not has_calc_or_conflict
    ):
        return "SIMPLE"

    # 4. Ambiguous -> defer to lightweight LLM classifier.
    return None


def classify_prompt(
    prompt: str,
    invoke_fn: InvokeFn,
    classifier_model: str = CLASSIFIER_MODEL_DEFAULT,
) -> Tuple[str, Optional[LLMCallResult]]:
    """Classify a prompt as SIMPLE or COMPLEX using heuristics + lightweight LLM fallback."""
    heuristic_decision = heuristic_classify(prompt)
    if heuristic_decision is not None:
        return heuristic_decision, None

    classifier_prompt = _CLASSIFIER_PROMPT_TEMPLATE.format(prompt=prompt)
    clf_result = invoke_fn(classifier_model, classifier_prompt)
    raw = clf_result.output.strip().upper()

    if "SIMPLE" in raw and "COMPLEX" not in raw:
        return "SIMPLE", clf_result
    if "COMPLEX" in raw and "SIMPLE" not in raw:
        return "COMPLEX", clf_result

    # Conservative fallback on unparseable classifier output
    first_token = raw.split()[0].strip(".,:;\"'`") if raw else ""
    if first_token == "SIMPLE":
        return "SIMPLE", clf_result
    return "COMPLEX", clf_result


def _parse_type_spec(spec: str) -> Tuple[Any, bool]:
    """Parse a lightweight schema type string like 'str|null' or 'float' into (python_type, nullable)."""
    parts = [p.strip().lower() for p in spec.split("|")]
    nullable = "null" in parts or "none" in parts
    non_null = [p for p in parts if p not in ("null", "none")]
    base = non_null[0] if non_null else "any"

    type_map: Dict[str, Any] = {
        "str": str,
        "string": str,
        "int": int,
        "integer": int,
        "float": Union[int, float],
        "number": Union[int, float],
        "bool": bool,
        "boolean": bool,
        "list": list,
        "array": list,
        "dict": dict,
        "object": dict,
        "any": Any,
    }
    py_type = type_map.get(base, Any)
    if nullable:
        return Optional[py_type], True
    return py_type, False


def _build_dynamic_pydantic_model(schema_dict: Dict[str, Any]) -> Tuple[Type[BaseModel], Dict[str, Tuple[str, bool]]]:
    """Dynamically construct a strict Pydantic v2 BaseModel from a structural schema dict."""
    if "fields" in schema_dict and isinstance(schema_dict["fields"], dict):
        field_specs = schema_dict["fields"]
    elif "required_keys" in schema_dict and isinstance(schema_dict["required_keys"], list):
        field_specs = {k: "any" for k in schema_dict["required_keys"]}
    else:
        field_specs = schema_dict

    field_definitions: Dict[str, Any] = {}
    parsed_meta: Dict[str, Tuple[str, bool]] = {}

    for field_name, spec in field_specs.items():
        spec_str = str(spec) if spec is not None else "any"
        py_type, nullable = _parse_type_spec(spec_str)
        base_token = next(
            (p.strip().lower() for p in spec_str.split("|") if p.strip().lower() not in ("null", "none")),
            "any",
        )
        parsed_meta[field_name] = (base_token, nullable)
        # All declared keys are required (`...`), even if their value may be None
        field_definitions[field_name] = (py_type, ...)

    class _StrictBase(BaseModel):
        model_config = ConfigDict(strict=True)

        @field_validator("*", mode="before")
        @classmethod
        def _coerce_int_to_float_and_block_bool_as_number(cls, v: Any, info: Any) -> Any:
            field_name = info.field_name
            if field_name not in parsed_meta:
                return v
            base_token, nullable = parsed_meta[field_name]

            # Block boolean masquerading as int/float
            if base_token in ("int", "integer", "float", "number") and isinstance(v, bool):
                raise ValueError(f"Field '{field_name}' expects numeric value, got bool")

            # Reject sentinel placeholder strings on nullable string fields
            if nullable and isinstance(v, str) and v.strip().lower() in _NULL_SENTINELS:
                raise ValueError(
                    f"Field '{field_name}' uses sentinel string '{v}' instead of JSON null"
                )
            return v

    dynamic_model = create_model(
        "DynamicExpectedSchema",
        __base__=_StrictBase,
        **field_definitions,
    )
    return dynamic_model, parsed_meta


def validate_response(
    output: str,
    prompt: str,
    expected_schema: Any = None,
) -> Tuple[bool, str]:
    """Deterministically validate a budget-model response before accepting it.

    Supports:
    - Pydantic BaseModel subclasses passed as `expected_schema`.
    - Structural dict schemas (e.g. {'invoice_id': 'str', 'po_number': 'str|null'}).
    - General JSON parseability check when the prompt explicitly demands JSON.
    """
    stripped = (output or "").strip()
    if not stripped:
        return False, "Empty model output"

    requires_json = expected_schema is not None or bool(_JSON_DEMAND_RE.search(prompt))

    if not requires_json:
        return True, "Valid non-empty text response"

    # Strict JSON check: disallow markdown code fences or prose wrapping
    if stripped.startswith("```") or stripped.endswith("```"):
        return False, "Output contains markdown code fences instead of raw JSON"

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON: {exc}"

    if not isinstance(parsed, dict):
        return False, f"Expected JSON object (dict), got {type(parsed).__name__}"

    if expected_schema is None:
        return True, "Valid JSON object"

    # Case 1: Caller passed a Pydantic BaseModel subclass
    if isinstance(expected_schema, type) and issubclass(expected_schema, BaseModel):
        try:
            expected_schema.model_validate(parsed)
        except ValidationError as exc:
            return False, f"Pydantic validation failed: {exc}"
        return True, "Valid Pydantic schema"

    # Case 2: Caller passed a structural dict schema (e.g., from Promptfoo vars)
    if isinstance(expected_schema, dict):
        dynamic_model, _ = _build_dynamic_pydantic_model(expected_schema)
        try:
            dynamic_model.model_validate(parsed)
        except ValidationError as exc:
            return False, f"Dynamic schema validation failed: {exc}"
        return True, "Valid structural JSON schema"

    return True, "Valid JSON object"


def route_and_execute(
    prompt: str,
    invoke_fn: InvokeFn,
    budget_model: str,
    frontier_model: str,
    expected_schema: Any = None,
    classifier_model: str = CLASSIFIER_MODEL_DEFAULT,
) -> Dict[str, Any]:
    """Execute the two-tier smart_router lane with cascade fallback on validation failure."""
    total_input_tokens = 0
    total_output_tokens = 0
    total_latency_ms = 0.0
    total_cost_usd = 0.0

    route_decision, clf_result = classify_prompt(
        prompt=prompt,
        invoke_fn=invoke_fn,
        classifier_model=classifier_model,
    )

    if clf_result is not None:
        total_input_tokens += clf_result.input_tokens
        total_output_tokens += clf_result.output_tokens
        total_latency_ms += clf_result.latency_ms
        total_cost_usd += clf_result.cost_usd

    if route_decision == "COMPLEX":
        frontier_res = invoke_fn(frontier_model, prompt)
        total_input_tokens += frontier_res.input_tokens
        total_output_tokens += frontier_res.output_tokens
        total_latency_ms += frontier_res.latency_ms
        total_cost_usd += frontier_res.cost_usd

        return {
            "output": frontier_res.output,
            "model_used": frontier_res.model_used,
            "route_decision": "COMPLEX",
            "escalated": False,
            "latency_ms": round(total_latency_ms, 2),
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "cost_usd": round(total_cost_usd, 8),
        }

    # Route SIMPLE -> try budget model first
    budget_res = invoke_fn(budget_model, prompt)
    total_input_tokens += budget_res.input_tokens
    total_output_tokens += budget_res.output_tokens
    total_latency_ms += budget_res.latency_ms
    total_cost_usd += budget_res.cost_usd

    is_valid, _reason = validate_response(
        output=budget_res.output,
        prompt=prompt,
        expected_schema=expected_schema,
    )

    if is_valid:
        return {
            "output": budget_res.output,
            "model_used": budget_res.model_used,
            "route_decision": "SIMPLE",
            "escalated": False,
            "latency_ms": round(total_latency_ms, 2),
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "cost_usd": round(total_cost_usd, 8),
        }

    # Cascade fallback: escalate failed SIMPLE response to frontier model
    frontier_res = invoke_fn(frontier_model, prompt)
    total_input_tokens += frontier_res.input_tokens
    total_output_tokens += frontier_res.output_tokens
    total_latency_ms += frontier_res.latency_ms
    total_cost_usd += frontier_res.cost_usd

    return {
        "output": frontier_res.output,
        "model_used": frontier_res.model_used,
        "route_decision": "SIMPLE",
        "escalated": True,
        "latency_ms": round(total_latency_ms, 2),
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "cost_usd": round(total_cost_usd, 8),
    }
