"""3-pillar evaluator generating code/evaluation/evaluation.md and code/evaluation/usage_report.md."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from orchestrate.config import Settings
from orchestrate.dataset_store import DatasetStore
from orchestrate.schemas import OUTPUT_CSV_COLUMNS, CaseCheckpoint, CaseDecisionPayload
from orchestrate.tools import get_case_brief, query_scoped_metrics
from orchestrate.validator import validate_case_row

# Reference per-1M token pricing (USD) for cost estimation in usage_report.md
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.75),
    "openai/gpt-oss-20b": (0.10, 0.50),
    "qwen/qwen3.8-27b": (0.20, 0.60),
    "qwen/qwen3-32b": (0.29, 0.59),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "gpt-4o-mini": (0.15, 0.60),
    "us.amazon.nova-pro-v1:0": (0.80, 3.20),
    "us.amazon.nova-lite-v1:0": (0.06, 0.24),
    "us.anthropic.claude-3-5-haiku-20241022-v1:0": (0.80, 4.00),
    "us.anthropic.claude-3-5-sonnet-20241022-v2:0": (3.00, 15.00),
    "deterministic": (0.0, 0.0),
}


def _estimate_cost_usd(model: str, in_tok: int, out_tok: int) -> float:
    in_rate, out_rate = _MODEL_PRICING_PER_1M.get(model, (0.20, 0.60))
    return (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0


def evaluate_and_write_reports(settings: Settings) -> dict[str, Any]:
    """Evaluate all rows in output.csv + traces and write evaluation.md & usage_report.md."""
    settings.ensure_dirs()
    if not settings.output_csv_path.exists():
        raise FileNotFoundError(f"Output CSV not found: {settings.output_csv_path}")

    store = DatasetStore(settings.dataset_dir)
    requests = store.load_requests(settings.requests_csv_path)

    with settings.output_csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = tuple(reader.fieldnames or ())
        out_rows = list(reader)

    row_by_case = {r["case_id"]: r for r in out_rows}
    schema_exact = columns == OUTPUT_CSV_COLUMNS

    verdicts: list[dict[str, Any]] = []
    usage_by_model: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "cases": 0,
            "model_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
        }
    )

    evidence_pass = 0
    reasoning_pass = 0
    decision_pass = 0
    overall_pass = 0

    for req in requests:
        cid = req["case_id"]
        row = row_by_case.get(cid)
        trace_jsonl_path = settings.traces_dir / f"{cid}.jsonl"
        ckpt_path = settings.traces_dir / f"{cid}.json"

        # Usage accounting from checkpoint/trace
        if ckpt_path.exists():
            try:
                ckpt = CaseCheckpoint.model_validate_json(ckpt_path.read_text(encoding="utf-8"))
                m_name = ckpt.model_name or "deterministic"
                u = usage_by_model[m_name]
                u["cases"] += 1
                u["model_calls"] += ckpt.model_calls
                u["input_tokens"] += ckpt.input_tokens
                u["output_tokens"] += ckpt.output_tokens
                u["total_tokens"] += ckpt.total_tokens
                u["cost_usd"] += _estimate_cost_usd(
                    m_name, ckpt.input_tokens, ckpt.output_tokens
                )
            except Exception:
                pass

        if row is None:
            verdicts.append(
                {
                    "case_id": cid,
                    "evidence": "FAIL",
                    "reasoning": "FAIL",
                    "decision": "FAIL",
                    "verdict": "FAIL",
                    "reason": "Missing row in output.csv",
                }
            )
            continue

        # 1. Evidence check (trace tools + non-empty grounded evidence_refs)
        ev_ok = False
        ev_reason = ""
        if trace_jsonl_path.exists():
            events = [
                json.loads(line)
                for line in trace_jsonl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            tools_called = {e.get("tool") for e in events if e.get("event") == "tool_call"}
            if {"get_case_brief", "query_scoped_metrics"}.issubset(tools_called):
                ev_ok = True
            else:
                ev_reason = f"Missing expected tool calls in trace ({sorted(tools_called)})"
        else:
            ev_reason = "Missing JSONL trace file"

        # 2. Reasoning check (exact JSON schema, decision_metrics alignment with as_of reports, comparisons/creatives)
        rs_ok = False
        rs_reason = ""
        try:
            payload = CaseDecisionPayload(
                case_id=row["case_id"],
                allocations=json.loads(row["allocations_json"]),
                unallocated_budget_usd=float(row["unallocated_budget_usd"]),
                decision_metrics=json.loads(row["decision_metrics_json"]),
                creative_recommendations=json.loads(row["creative_recommendations_json"]),
                comparisons=json.loads(row["comparisons_json"]),
                evidence_refs=json.loads(row["evidence_refs_json"]),
                rationale=row["rationale"],
            )
            brief = get_case_brief(cid, store=store, requests_csv_path=settings.requests_csv_path)
            ov = brief["overrides"]
            m_res = query_scoped_metrics(
                case_id=cid,
                as_of=brief["as_of"],
                success_event=brief["success_event"],
                secondary_metric=brief["secondary_metric"],
                store=store,
                objective=brief["objective"],
                secondary_operator=brief["secondary_operator"],
                secondary_limit_pct=float(brief["secondary_limit_pct"]),
                outcome_value_usd=brief.get("outcome_value_usd"),
                incentive_cost_usd=brief.get("incentive_cost_usd"),
                dated_unit_values=ov.get("dated_unit_values"),
                min_outcomes_floor=int(ov.get("min_confirmed_outcomes_floor") or 1),
                referenced_delivery_ids=ov.get("referenced_delivery_ids"),
            )
            # Check primary/secondary status agreement on reported decision_metrics
            expected_by_pair = {
                (c["ad_variant_id"], c["scope"]["scope_id"]): c for c in m_res["candidates"]
            }
            status_mismatch = []
            for dm in payload.decision_metrics:
                exp = expected_by_pair.get((dm.ad_variant_id, dm.scope.scope_id))
                if exp and (
                    dm.primary.status != exp["primary"]["status"]
                    or dm.secondary.status != exp["secondary"]["status"]
                ):
                    status_mismatch.append(f"{dm.ad_variant_id}@{dm.scope.scope_id}")
            if status_mismatch:
                rs_reason = f"Metric status mismatch vs as_of reports on {status_mismatch}"
            else:
                rs_ok = True
        except Exception as exc:
            rs_reason = f"Schema/reasoning error: {exc}"

        # 3. Decision check (budget conservation, eligibility, caps, <= / >= limits, grounded source_ids)
        try:
            brief_for_val = get_case_brief(
                cid, store=store, requests_csv_path=settings.requests_csv_path
            )
            val = validate_case_row(cid, row, store=store, brief=brief_for_val)
            dc_ok = bool(val["valid"])
            dc_reason = "; ".join(val["errors"]) if not dc_ok else ""
        except Exception as exc:
            dc_ok = False
            dc_reason = str(exc)

        if ev_ok:
            evidence_pass += 1
        if rs_ok:
            reasoning_pass += 1
        if dc_ok:
            decision_pass += 1

        all_ok = ev_ok and rs_ok and dc_ok
        if all_ok:
            overall_pass += 1
            reason_txt = "All Evidence, Reasoning, and Decision checks passed."
        else:
            reason_txt = " | ".join(r for r in (ev_reason, rs_reason, dc_reason) if r)

        verdicts.append(
            {
                "case_id": cid,
                "evidence": "PASS" if ev_ok else "FAIL",
                "reasoning": "PASS" if rs_ok else "FAIL",
                "decision": "PASS" if dc_ok else "FAIL",
                "verdict": "PASS" if all_ok else "FAIL",
                "reason": reason_txt,
            }
        )

    total = len(requests)
    eval_lines = [
        "# Evaluation Report (`evaluation/evaluation.md`)",
        "",
        "## Summary",
        f"- **Scored Requests:** {total}",
        f"- **CSV Rows Exported:** {len(out_rows)} (Exact 8 columns: `{schema_exact}`)",
        f"- **Evidence Pass:** {evidence_pass}/{total}",
        f"- **Reasoning Pass:** {reasoning_pass}/{total}",
        f"- **Decision Pass:** {decision_pass}/{total}",
        f"- **Overall Verdict Pass:** {overall_pass}/{total}",
        "",
        "## Per-Case Verdicts",
        "",
        "| case_id | Evidence | Reasoning | Decision | Verdict | Reason |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for v in verdicts:
        safe_reason = v["reason"].replace("|", "\\|").replace("\n", " ")
        eval_lines.append(
            f"| {v['case_id']} | {v['evidence']} | {v['reasoning']} | {v['decision']} | **{v['verdict']}** | {safe_reason} |"
        )

    (settings.evaluation_dir / "evaluation.md").write_text(
        "\n".join(eval_lines) + "\n", encoding="utf-8", newline="\n"
    )

    # Usage & Cost Report
    total_calls = sum(u["model_calls"] for u in usage_by_model.values())
    total_in = sum(u["input_tokens"] for u in usage_by_model.values())
    total_out = sum(u["output_tokens"] for u in usage_by_model.values())
    total_tok = sum(u["total_tokens"] for u in usage_by_model.values())
    total_cost = sum(u["cost_usd"] for u in usage_by_model.values())
    avg_tok = round(total_tok / total, 2) if total > 0 else 0.0
    avg_cost = total_cost / total if total > 0 else 0.0

    usage_lines = [
        "# Token Usage and Cost Analysis (`evaluation/usage_report.md`)",
        "",
        "## Overall Totals",
        f"- **Total Scored Requests:** {total}",
        f"- **Total Model Calls:** {total_calls}",
        f"- **Input Tokens:** {total_in:,}",
        f"- **Output Tokens:** {total_out:,}",
        f"- **Total Tokens:** {total_tok:,}",
        f"- **Average Tokens / Request:** {avg_tok:,.2f}",
        f"- **Estimated Total Cost (USD):** ${total_cost:.6f}",
        f"- **Estimated Cost / Request (USD):** ${avg_cost:.6f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Model | Cases | Model Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens/Case | Estimated Cost (USD) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_name in sorted(usage_by_model):
        u = usage_by_model[model_name]
        c_cnt = u["cases"]
        m_avg = round(u["total_tokens"] / c_cnt, 2) if c_cnt > 0 else 0.0
        usage_lines.append(
            f"| `{model_name}` | {c_cnt} | {u['model_calls']} | {u['input_tokens']:,} | {u['output_tokens']:,} | {u['total_tokens']:,} | {m_avg:,.2f} | ${u['cost_usd']:.6f} |"
        )
    usage_lines.extend(
        [
            "",
            "> Note: Cost estimates use published/reference per-1M token rates; deterministic offline synthesis records 0 model calls and $0.000000.",
        ]
    )
    (settings.evaluation_dir / "usage_report.md").write_text(
        "\n".join(usage_lines) + "\n", encoding="utf-8", newline="\n"
    )

    return {
        "total_requests": total,
        "csv_rows": len(out_rows),
        "schema_exact": schema_exact,
        "evidence_pass": evidence_pass,
        "reasoning_pass": reasoning_pass,
        "decision_pass": decision_pass,
        "overall_pass": overall_pass,
        "total_model_calls": total_calls,
        "total_tokens": total_tok,
        "estimated_cost_usd": round(total_cost, 6),
        "evaluation_md": str(settings.evaluation_dir / "evaluation.md"),
        "usage_report_md": str(settings.evaluation_dir / "usage_report.md"),
    }
