# `llm-tco-router`

A Python + [Promptfoo](https://www.promptfoo.dev/) benchmark comparing three LLM execution lanes—**`always_budget`**, **`always_frontier`**, and **`smart_router`**—on **accuracy**, **end-to-end latency (ms)**, and **realized USD cost (TCO)**.

---

## Architecture

`smart_router` combines zero-cost heuristics, a lightweight `gemini-3.5-flash-lite` complexity classifier, and a **deterministic cascade fallback**:

```mermaid
flowchart LR
    P["Incoming Prompt"] --> H{"Fast Heuristics\n($0, <1ms)"}
    H -->|"Obvious SIMPLE"| B["BUDGET_MODEL\n(gemini-3.5-flash-lite)"]
    H -->|"Obvious COMPLEX"| F["FRONTIER_MODEL\n(gemini-4-carbon)"]
    H -->|"Ambiguous (e.g., messy JSON)"| CLF["Flash-Lite Classifier\n(cost & latency tracked)"]
    CLF -->|"SIMPLE"| B
    CLF -->|"COMPLEX"| F
    B --> V{"Deterministic Validation\n(Pydantic / Strict JSON)"}
    V -->|"Pass"| OUT["Return Output + Realized TCO"]
    V -->|"Fail (Cascade Fallback)"| ESC["Re-run on FRONTIER_MODEL\n(escalated=true, sum all calls)"]
    ESC --> OUT
    F --> OUT
```

### Key Design Principles
- **Honest TCO accounting**: When the lightweight classifier is invoked or a cascade escalation occurs, tokens, latency, and USD cost are summed across **every** LLM call. Thinking tokens (`thoughts_token_count`) are counted toward `output_tokens` to match Gemini API billing.
- **No ground-truth leakage**: `expected_schema` passed to `smart_router` contains only structural field types and nullability (`str`, `float`, `str|null`). Ground-truth answers are evaluated strictly inside `evals/assert_quality.py`.
- **Deterministic quality assertions**: Pure-Python grading across `exact_label`, `json_schema` (with strict `null` vs. `"N/A"` checking), and `numeric_tolerance` (`±0.01`).

---

## Pricing Catalog (`src/pricing.py`)

| Model | Input ($ / 1M tokens) | Output ($ / 1M tokens) |
| :--- | :---: | :---: |
| `gemini-2.5-flash-lite` | $0.10 | $0.40 |
| `gemini-3.5-flash-lite` *(default budget)* | $0.30 | $2.50 |
| `gemini-3.8-flash` | $0.75 | $3.75 |
| `gemini-4-hydrogen` | $1.50 | $7.50 |
| `gemini-4-carbon` *(default frontier)* | $4.00 | $20.00 |

---

## Benchmark Dataset (`evals/dataset.yaml`)

30 deterministic enterprise prompts split evenly across three difficulty tiers:
- **10 Simple (`exact_label`)**: Support ticket department routing, sentiment & intent tagging, and single-entity extraction.
- **10 Medium (`json_schema`)**: Strict JSON extraction from messy invoices, vendor emails, receipts, and legal/incident notes with explicit `null` handling for missing fields.
- **10 Hard (`numeric_tolerance`)**: Multi-step SaaS financial math (mid-cycle proration, NRR cohort exclusions, graduated overage + SLA credit scope, CPI collar ramps, ASC 606 deferred revenue, GM-adjusted CAC payback, sales clawback tiers, multi-currency `2/10 Net 30` VAT) and contract precedence conflicts (MSA vs. Order Form vs. DPA / Enterprise Addendum).

---

## Project Structure

```text
llm-tco-router/
├── src/
│   ├── pricing.py          # Model USD pricing catalog & calculate_cost()
│   ├── router.py           # Heuristics, flash-lite classifier & cascade fallback
│   └── runner.py           # google-genai runner exposing run_lane()
├── evals/
│   ├── provider.py         # Promptfoo Python provider wrapping run_lane()
│   ├── assert_quality.py   # Deterministic Python assertions (get_assert)
│   ├── promptfooconfig.yaml# 3-lane Windows Promptfoo configuration
│   └── dataset.yaml        # 30 enterprise benchmark test cases
├── tests/
│   └── test_offline.py     # Offline unit + mocked end-to-end contract tests
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Quickstart (Windows / PowerShell)

### 1. Create the Python 3.11 virtual environment & install dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure environment variables
```powershell
Copy-Item .env.example .env
```
Edit `.env` and set your `GEMINI_API_KEY` (and optionally override `BUDGET_MODEL` / `FRONTIER_MODEL`).

### 3. Run offline verification tests (no API key required)
```powershell
.\.venv\Scripts\python.exe -m unittest tests/test_offline.py -v
```

### 4. Run the live Promptfoo benchmark
```powershell
cd evals
npx promptfoo@latest eval -o router_v1.json
```

View results interactively in the Promptfoo UI:
```powershell
npx promptfoo@latest view
```
