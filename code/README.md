# Marketing Agency Budget Allocation Agent (`code/`)

Evidence-grounded hybrid deterministic + multi-lane LLM pipeline for the **HackerRank Orchestrate December 2026** challenge.

## Architecture

- **Read-Only Relational Store (`code/orchestrate/dataset_store.py`)**: Queries all 8 SQLite databases (`case_scopes.sqlite`, `delivery_report.sqlite`, `outcome_reports.sqlite`, `secondary_reports.sqlite`, `ad_limits.sqlite`, `ads.sqlite`, `ab_tests.sqlite`, `video_segment_metrics.sqlite`) plus `dataset/campaign_briefs/*.md` and CSV requests.
- **Deterministic Tools & Gate (`code/orchestrate/tools.py`, `code/orchestrate/validator.py`)**:
  - `get_case_brief`: Loads request fields, campaign brief markdown, and prompt overrides (minimum outcome floors, `effective_on <= as_of` unit contributions, shared caps, complete-block quotes, test arm costs, and `delivery_*` / `ab-test_*` refs).
  - `query_scoped_metrics`: Enforces `delivery_date <= as_of` and `reported_on <= as_of`, distinguishes `"confirmed"` vs. `"pending"` (`settles_on > as_of` or `null` counts) vs. `"unavailable"`, enforces `eligible == 1` scopes, `ad_source == "campaign"` vs. `"peer"`, `case_scopes.max_spend_usd`, `ad_limits.max_spend_usd`, and dynamic `<=` / `>=` guardrails.
  - `query_experiments_and_creatives`: Retrieves `ab_tests` (`reported_on <= as_of`), `video_segment_metrics`, and `ads` (campaign + peer), sanitizing untrusted ad copy against prompt injection.
  - `validate_case_row`: Enforces exact `dataset/output_json.md` schemas, `sum(allocation_usd) + unallocated_budget_usd == budget_usd` (`1e-6`), eligibility, caps, `<=` / `>=` guardrails, and grounded `source_id` checks.
- **Multi-Lane Agent & Evaluator (`code/orchestrate/agent.py`, `code/orchestrate/runner.py`, `code/orchestrate/evaluator.py`)**:
  - Supports multi-account / multi-model parallel lanes (`LLM_LANE_1_*`, `LLM_LANE_2_*`, `LLM_LANE_3_*`), single-key `GROQ_API_KEY` / `OPENAI_API_KEY`, or deterministic `offline` mode.
  - Produces `output.csv` at the repository root (UTF-8, LF), per-case traces in `code/traces/`, and reports in `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`.

## Setup

```bash
python3 -m pip install -r code/requirements.txt
cp code/.env.example code/.env   # Optional: configure LLM_LANE_* or GROQ_API_KEY / OPENAI_API_KEY
```

## Reproduce `output.csv` and Evaluator Reports

From the repository root (`hackerrank-orchestrate-december26/`):

```bash
# Run all 500 scored requests -> output.csv + evaluation/evaluation.md + evaluation/usage_report.md
python3 code/main.py

# Optional flags:
python3 code/main.py --resume --retry-fallbacks   # Resume interrupted runs or retry rate-limit fallbacks
python3 code/main.py --dataset sample             # Run against the 37 sample requests
python3 code/main.py --provider offline           # Force deterministic offline mode
```

## How Comparisons, Evaluation & Reproducibility Work

- **Comparisons (`comparisons_json`)**: Completed `ab_tests.sqlite` entries (`reported_on <= as_of`) are joined to arm deliveries/outcomes/secondaries to produce `status: "analyzed"` comparisons; follow-up single-variable tests requested in the prompt produce `status: "proposed"` designs with `decision_rule` and test budget/deadline feasibility.
- **Evaluator (`code/orchestrate/evaluator.py`)**: Scores every row across **Evidence** (trace tool coverage & grounded `source_id`s), **Reasoning** (schema validity & `as_of` status agreement), and **Decision** (budget conservation, eligibility, caps, and dynamic `<=` / `>=` guardrails), emitting `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`.
- **Reproducibility & Nondeterminism**: Arithmetic, temporal cutoffs, caps, and guardrail checks are 100% deterministic in Python (`temperature=0.0` is used for LLM calls). Minor wording variations in `rationale` or `finding` across LLM models/runs are bounded by the deterministic validator gate, while `--provider offline` yields bit-for-bit reproducible output.

## Unit Tests

```bash
pytest code/tests -v
```
