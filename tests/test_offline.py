"""Offline unit and mocked end-to-end contract tests for llm-tco-router."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Dict, List, Tuple
from unittest.mock import patch

from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.assert_quality import get_assert
from evals.provider import call_api
from src.pricing import PRICING_CATALOG, calculate_cost
from src.router import LLMCallResult, heuristic_classify, validate_response
from src.runner import run_lane


class InvoicePydanticSchema(BaseModel):
    vendor_name: str
    invoice_number: str
    po_number: str | None
    total_amount: float


class TestPricing(unittest.TestCase):
    def test_all_catalog_models_exact_rates(self) -> None:
        expected_1m_rates = {
            "gemini-2.5-flash-lite": (0.10, 0.40),
            "gemini-3.5-flash-lite": (0.30, 2.50),
            "gemini-3.8-flash": (0.75, 3.75),
            "gemini-4-hydrogen": (1.50, 7.50),
            "gemini-4-carbon": (4.00, 20.00),
        }
        self.assertEqual(set(PRICING_CATALOG.keys()), set(expected_1m_rates.keys()))
        for model, (in_rate, out_rate) in expected_1m_rates.items():
            self.assertAlmostEqual(calculate_cost(model, 1_000_000, 0), in_rate, places=8)
            self.assertAlmostEqual(calculate_cost(model, 0, 1_000_000), out_rate, places=8)
            self.assertAlmostEqual(
                calculate_cost(model, 500_000, 250_000),
                0.5 * in_rate + 0.25 * out_rate,
                places=8,
            )

    def test_prefix_normalization_and_validation(self) -> None:
        self.assertAlmostEqual(
            calculate_cost("models/gemini-3.5-flash-lite", 1000, 500),
            (1000 / 1_000_000) * 0.30 + (500 / 1_000_000) * 2.50,
            places=10,
        )
        self.assertEqual(calculate_cost("gemini-4-carbon", 0, 0), 0.0)
        with self.assertRaises(ValueError):
            calculate_cost("unknown-model-v99", 100, 100)
        with self.assertRaises(ValueError):
            calculate_cost("gemini-4-carbon", -1, 10)


class TestAssertQuality(unittest.TestCase):
    def test_exact_label(self) -> None:
        ctx = {"vars": {"assert_mode": "exact_label", "expected": "BILLING"}}
        self.assertTrue(get_assert("BILLING", ctx)["pass"])
        self.assertTrue(get_assert("  billing. ", ctx)["pass"])
        self.assertTrue(get_assert('"Billing"', ctx)["pass"])
        self.assertFalse(get_assert("SECURITY", ctx)["pass"])
        self.assertFalse(get_assert("", ctx)["pass"])

    def test_json_schema_pass_and_failures(self) -> None:
        ctx = {
            "vars": {
                "assert_mode": "json_schema",
                "required_keys": ["vendor_name", "po_number", "total_amount", "auto_renew"],
                "expected_values": {
                    "vendor_name": "Apex Cloud Systems",
                    "po_number": None,
                    "total_amount": 4825.50,
                    "auto_renew": False,
                },
            }
        }
        valid_json = json.dumps(
            {
                "vendor_name": "apex cloud systems",
                "po_number": None,
                "total_amount": 4825.5,
                "auto_renew": False,
            }
        )
        self.assertTrue(get_assert(valid_json, ctx)["pass"])

        # Sentinel "N/A" instead of null must fail
        bad_null = json.dumps(
            {
                "vendor_name": "Apex Cloud Systems",
                "po_number": "N/A",
                "total_amount": 4825.50,
                "auto_renew": False,
            }
        )
        self.assertFalse(get_assert(bad_null, ctx)["pass"])

        # Markdown-fenced JSON must fail
        fenced = f"```json\n{valid_json}\n```"
        self.assertFalse(get_assert(fenced, ctx)["pass"])

        # Missing required key must fail
        missing_key = json.dumps({"vendor_name": "Apex Cloud Systems", "total_amount": 4825.50})
        self.assertFalse(get_assert(missing_key, ctx)["pass"])

        # Boolean where number expected (or int 0 where False expected) must fail
        bool_confusion = json.dumps(
            {
                "vendor_name": "Apex Cloud Systems",
                "po_number": None,
                "total_amount": 4825.50,
                "auto_renew": 0,
            }
        )
        self.assertFalse(get_assert(bool_confusion, ctx)["pass"])

    def test_numeric_tolerance(self) -> None:
        ctx = {"vars": {"assert_mode": "numeric_tolerance", "expected": 14399.76, "tolerance": 0.01}}
        self.assertTrue(get_assert("Step 1: 17280. Final amount due: $14,399.76.", ctx)["pass"])
        self.assertTrue(get_assert("14399.77", ctx)["pass"])
        self.assertTrue(get_assert("14399.75", ctx)["pass"])
        self.assertFalse(get_assert("14399.78", ctx)["pass"])
        self.assertFalse(get_assert("No numbers here", ctx)["pass"])

        neg_ctx = {"vars": {"assert_mode": "numeric_tolerance", "expected": -320.50, "tolerance": 0.01}}
        self.assertTrue(get_assert("Net variance: -$320.50", neg_ctx)["pass"])


class TestRouterValidation(unittest.TestCase):
    def test_pydantic_and_structural_validation(self) -> None:
        valid_payload = json.dumps(
            {
                "vendor_name": "Apex Cloud Systems",
                "invoice_number": "INV-1",
                "po_number": None,
                "total_amount": 100.25,
            }
        )
        ok, _ = validate_response(valid_payload, "Return valid JSON", InvoicePydanticSchema)
        self.assertTrue(ok)

        structural = {
            "vendor_name": "str",
            "invoice_number": "str",
            "po_number": "str|null",
            "total_amount": "float",
        }
        ok2, _ = validate_response(valid_payload, "Return valid JSON", structural)
        self.assertTrue(ok2)

        # Sentinel string on nullable field fails cascade validator
        bad_sentinel = json.dumps(
            {
                "vendor_name": "Apex Cloud Systems",
                "invoice_number": "INV-1",
                "po_number": "N/A",
                "total_amount": 100.25,
            }
        )
        ok3, _ = validate_response(bad_sentinel, "Return valid JSON", structural)
        self.assertFalse(ok3)


class TestMockedProviderToAssertContract(unittest.TestCase):
    def _make_mock_invoker(
        self,
        responses: Dict[Tuple[str, str], Tuple[str, int, int, float]],
        call_log: List[Tuple[str, str]],
    ):
        def _fake_call_gemini(model: str, prompt: str) -> LLMCallResult:
            call_log.append((model, prompt))
            key = ("classifier" if "You are an LLM traffic router." in prompt else "task", model)
            output, in_tok, out_tok, lat_ms = responses[key]
            return LLMCallResult(
                output=output,
                model_used=model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=lat_ms,
                cost_usd=calculate_cost(model, in_tok, out_tok),
            )

        return _fake_call_gemini

    def test_always_budget_lane_contract(self) -> None:
        call_log: List[Tuple[str, str]] = []
        mock_fn = self._make_mock_invoker(
            {("task", "gemini-3.5-flash-lite"): ("BILLING", 120, 4, 85.4)},
            call_log,
        )
        prompt = (
            "Route this enterprise support ticket to exactly one department: BILLING or LEGAL.\n"
            "Respond with ONLY the exact department label and nothing else."
        )
        context = {"vars": {"assert_mode": "exact_label", "expected": "BILLING"}}

        with patch("src.runner._call_gemini", side_effect=mock_fn):
            res = call_api(prompt, {"config": {"lane": "always_budget"}}, context)

        self.assertEqual(len(call_log), 1)
        self.assertEqual(res["output"], "BILLING")
        self.assertEqual(res["tokenUsage"], {"total": 124, "prompt": 120, "completion": 4})
        self.assertAlmostEqual(
            res["cost"], calculate_cost("gemini-3.5-flash-lite", 120, 4), places=8
        )
        self.assertEqual(res["metadata"]["model_used"], "gemini-3.5-flash-lite")
        self.assertEqual(res["metadata"]["route_decision"], "BUDGET")
        self.assertFalse(res["metadata"]["escalated"])
        self.assertEqual(res["metadata"]["latency_ms"], 85.4)
        self.assertTrue(get_assert(res["output"], context)["pass"])

    def test_always_frontier_lane_contract(self) -> None:
        call_log: List[Tuple[str, str]] = []
        mock_fn = self._make_mock_invoker(
            {("task", "gemini-4-carbon"): ("Final calculation: $14,399.76", 400, 150, 910.2)},
            call_log,
        )
        prompt = "Calculate the exact final USD amount due on this mid-cycle SaaS expansion invoice."
        context = {"vars": {"assert_mode": "numeric_tolerance", "expected": 14399.76, "tolerance": 0.01}}

        with patch("src.runner._call_gemini", side_effect=mock_fn):
            res = call_api(prompt, {"config": {"lane": "always_frontier"}}, context)

        self.assertEqual(len(call_log), 1)
        self.assertEqual(res["tokenUsage"], {"total": 550, "prompt": 400, "completion": 150})
        self.assertAlmostEqual(res["cost"], calculate_cost("gemini-4-carbon", 400, 150), places=8)
        self.assertEqual(res["metadata"]["model_used"], "gemini-4-carbon")
        self.assertEqual(res["metadata"]["route_decision"], "FRONTIER")
        self.assertFalse(res["metadata"]["escalated"])
        self.assertTrue(get_assert(res["output"], context)["pass"])

    def test_smart_router_simple_heuristic_no_escalation(self) -> None:
        call_log: List[Tuple[str, str]] = []
        mock_fn = self._make_mock_invoker(
            {("task", "gemini-3.5-flash-lite"): ("SECURITY", 95, 3, 72.1)},
            call_log,
        )
        prompt = (
            "Route this enterprise support ticket to exactly one department: BILLING, SECURITY.\n"
            "Ticket: 'Unauthorized OAuth token accessed audit logs.'\n"
            "Respond with ONLY the exact department label and nothing else."
        )
        context = {"vars": {"assert_mode": "exact_label", "expected": "SECURITY"}}

        with patch("src.runner._call_gemini", side_effect=mock_fn):
            res = call_api(prompt, {"config": {"lane": "smart_router"}}, context)

        # Heuristic skips classifier -> only 1 call to budget model
        self.assertEqual(len(call_log), 1)
        self.assertEqual(res["metadata"]["model_used"], "gemini-3.5-flash-lite")
        self.assertEqual(res["metadata"]["route_decision"], "SIMPLE")
        self.assertFalse(res["metadata"]["escalated"])
        self.assertTrue(get_assert(res["output"], context)["pass"])

    def test_smart_router_cascade_fallback_sums_all_calls(self) -> None:
        """Verify classifier -> failed budget JSON -> frontier escalation sums tokens, latency, and USD."""
        call_log: List[Tuple[str, str]] = []
        valid_frontier_json = json.dumps(
            {
                "vendor_name": "Apex Cloud Systems",
                "invoice_number": "INV-2026-4419",
                "po_number": None,
                "total_amount": 4825.50,
            }
        )
        mock_fn = self._make_mock_invoker(
            {
                ("classifier", "gemini-3.5-flash-lite"): ("SIMPLE", 140, 2, 45.0),
                # Budget model violates strict JSON by returning "N/A" and markdown fences
                ("task", "gemini-3.5-flash-lite"): (
                    '```json\n{"vendor_name": "Apex Cloud Systems", "po_number": "N/A"}\n```',
                    200,
                    40,
                    90.5,
                ),
                ("task", "gemini-4-carbon"): (valid_frontier_json, 200, 55, 620.3),
            },
            call_log,
        )
        prompt = (
            "Extract structured fields from the messy invoice email below into a valid JSON object.\n"
            "Return ONLY a valid JSON object with no markdown fences."
        )
        context = {
            "vars": {
                "assert_mode": "json_schema",
                "expected_schema": {
                    "vendor_name": "str",
                    "invoice_number": "str",
                    "po_number": "str|null",
                    "total_amount": "float",
                },
                "required_keys": ["vendor_name", "invoice_number", "po_number", "total_amount"],
                "expected_values": {
                    "vendor_name": "Apex Cloud Systems",
                    "invoice_number": "INV-2026-4419",
                    "po_number": None,
                    "total_amount": 4825.50,
                },
            }
        }

        with patch("src.runner._call_gemini", side_effect=mock_fn):
            res = call_api(prompt, {"config": {"lane": "smart_router"}}, context)

        # 3 calls total: classifier + budget (failed validation) + frontier (escalation)
        self.assertEqual(len(call_log), 3)
        self.assertEqual(res["metadata"]["model_used"], "gemini-4-carbon")
        self.assertEqual(res["metadata"]["route_decision"], "SIMPLE")
        self.assertTrue(res["metadata"]["escalated"])
        self.assertEqual(res["tokenUsage"]["prompt"], 140 + 200 + 200)
        self.assertEqual(res["tokenUsage"]["completion"], 2 + 40 + 55)
        self.assertEqual(res["tokenUsage"]["total"], 540 + 97)
        self.assertAlmostEqual(res["metadata"]["latency_ms"], 45.0 + 90.5 + 620.3, places=2)

        expected_total_cost = (
            calculate_cost("gemini-3.5-flash-lite", 140, 2)
            + calculate_cost("gemini-3.5-flash-lite", 200, 40)
            + calculate_cost("gemini-4-carbon", 200, 55)
        )
        self.assertAlmostEqual(res["cost"], expected_total_cost, places=8)
        self.assertTrue(get_assert(res["output"], context)["pass"])

    def test_smart_router_complex_direct_to_frontier(self) -> None:
        call_log: List[Tuple[str, str]] = []
        mock_fn = self._make_mock_invoker(
            {("task", "gemini-4-carbon"): ("DPA governs. Liability payout = $810,000.00", 350, 120, 810.0)},
            call_log,
        )
        prompt = (
            "Resolve the contract precedence conflict between MSA Section 10.2 and DPA Section 7 "
            "(DPA supersedes MSA) and determine the exact maximum USD liability."
        )
        context = {"vars": {"assert_mode": "numeric_tolerance", "expected": 810000.0, "tolerance": 0.01}}

        with patch("src.runner._call_gemini", side_effect=mock_fn):
            res = call_api(prompt, {"config": {"lane": "smart_router"}}, context)

        self.assertEqual(len(call_log), 1)
        self.assertEqual(res["metadata"]["model_used"], "gemini-4-carbon")
        self.assertEqual(res["metadata"]["route_decision"], "COMPLEX")
        self.assertFalse(res["metadata"]["escalated"])
        self.assertTrue(get_assert(res["output"], context)["pass"])

    def test_invalid_lane_raises(self) -> None:
        with self.assertRaises(ValueError):
            run_lane("hello", "nonexistent_lane")


class TestDatasetIntegrity(unittest.TestCase):
    def test_dataset_structure_and_routing_heuristics(self) -> None:
        """Validate dataset.yaml has 30 prompts (10/10/10), no ground-truth leakage, and clean heuristics."""
        dataset_path = REPO_ROOT / "evals" / "dataset.yaml"
        self.assertTrue(dataset_path.exists())

        # Parse dataset.yaml using PyYAML if available, otherwise fall back to minimal structure check
        try:
            import yaml  # type: ignore
        except ImportError:
            # Count entries and verify tier markers directly
            raw = dataset_path.read_text(encoding="utf-8")
            self.assertEqual(raw.count("tier: simple"), 10)
            self.assertEqual(raw.count("tier: medium"), 10)
            self.assertEqual(raw.count("tier: hard"), 10)
            return

        cases = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))
        self.assertEqual(len(cases), 30)

        tier_counts = {"simple": 0, "medium": 0, "hard": 0}
        for case in cases:
            v = case["vars"]
            tier = v["tier"]
            tier_counts[tier] += 1
            self.assertIn(v["assert_mode"], {"exact_label", "json_schema", "numeric_tolerance"})

            decision = heuristic_classify(v["prompt"])
            if tier == "simple":
                self.assertEqual(decision, "SIMPLE", f"Simple prompt misclassified: {case['description']}")
            elif tier == "medium":
                self.assertIsNone(decision, f"Medium prompt bypassed classifier: {case['description']}")
                self.assertIn("expected_schema", v)
                # Ensure no ground-truth values leaked into expected_schema
                for field_spec in v["expected_schema"].values():
                    self.assertIn(field_spec, {"str", "str|null", "int", "int|null", "float", "float|null", "bool", "bool|null"})
            elif tier == "hard":
                self.assertEqual(decision, "COMPLEX", f"Hard prompt misclassified: {case['description']}")

        self.assertEqual(tier_counts, {"simple": 10, "medium": 10, "hard": 10})


if __name__ == "__main__":
    unittest.main()
