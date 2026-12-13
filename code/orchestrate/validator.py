"""Deterministic pre-commit validator enforcing budget conservation, eligibility, caps, <=/>= guardrails, and citations."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

from pydantic import ValidationError

from orchestrate.dataset_store import DatasetStore
from orchestrate.schemas import CaseDecisionPayload, ValidationResult
from orchestrate.tools import (
    get_case_brief,
    query_experiments_and_creatives,
    query_scoped_metrics,
)


def validate_case_row(
    case_id: str,
    row_payload: dict[str, Any],
    *,
    store: DatasetStore,
    brief: dict[str, Any] | None = None,
    metrics_res: dict[str, Any] | None = None,
    exp_creatives_res: dict[str, Any] | None = None,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    if brief is None:
        brief = get_case_brief(case_id, store=store)

    overrides = brief.get("overrides") or {}
    min_floor = int(overrides.get("min_confirmed_outcomes_floor") or 1)

    if metrics_res is None:
        metrics_res = query_scoped_metrics(
            case_id=case_id,
            as_of=brief["as_of"],
            success_event=brief["success_event"],
            secondary_metric=brief["secondary_metric"],
            store=store,
            objective=brief["objective"],
            secondary_operator=brief["secondary_operator"],
            secondary_limit_pct=float(brief["secondary_limit_pct"]),
            outcome_value_usd=brief.get("outcome_value_usd"),
            incentive_cost_usd=brief.get("incentive_cost_usd"),
            dated_unit_values=overrides.get("dated_unit_values"),
            min_outcomes_floor=min_floor,
            referenced_delivery_ids=overrides.get("referenced_delivery_ids"),
        )

    if exp_creatives_res is None:
        del_ids = [c["delivery_id"] for c in metrics_res.get("candidates") or []]
        exp_creatives_res = query_experiments_and_creatives(
            case_id=case_id,
            campaign_id=brief["campaign_id"],
            as_of=brief["as_of"],
            store=store,
            delivery_ids=del_ids,
        )

    budget_usd = float(brief["budget_usd"])

    normalized = dict(row_payload)
    json_field_map = {
        "allocations_json": "allocations",
        "decision_metrics_json": "decision_metrics",
        "creative_recommendations_json": "creative_recommendations",
        "comparisons_json": "comparisons",
        "evidence_refs_json": "evidence_refs",
    }
    for json_col, model_field in json_field_map.items():
        if json_col in normalized and model_field not in normalized:
            raw_val = normalized.pop(json_col)
            if isinstance(raw_val, str):
                try:
                    normalized[model_field] = json.loads(raw_val)
                except json.JSONDecodeError as exc:
                    errors.append(f"Invalid JSON in {json_col}: {exc}")
                    normalized[model_field] = []
            else:
                normalized[model_field] = raw_val

    try:
        payload = CaseDecisionPayload.model_validate(normalized)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(x) for x in err["loc"])
            errors.append(f"Schema error at {loc}: {err['msg']}")
        return ValidationResult(
            valid=False,
            errors=errors,
            warnings=warnings,
            computed_total_allocated_usd=0.0,
            expected_unallocated_budget_usd=budget_usd,
        ).model_dump(mode="json")

    if payload.case_id != case_id:
        errors.append(f"case_id mismatch: expected {case_id}, got {payload.case_id}")

    total_allocated = sum(item.allocation_usd for item in payload.allocations)
    unallocated = payload.unallocated_budget_usd

    if unallocated < -tolerance:
        errors.append(f"unallocated_budget_usd must be >= 0, got {unallocated}")
    if abs((total_allocated + unallocated) - budget_usd) > tolerance:
        errors.append(
            f"Budget conservation failed: allocated ({total_allocated:.6f}) + "
            f"unallocated ({unallocated:.6f}) != budget_usd ({budget_usd:.6f})"
        )

    for idx, dm in enumerate(payload.decision_metrics):
        if dm.secondary.name != brief["secondary_metric"]:
            errors.append(
                f"decision_metrics[{idx}].secondary.name '{dm.secondary.name}' != '{brief['secondary_metric']}'"
            )
        if dm.secondary.operator != brief["secondary_operator"]:
            errors.append(
                f"decision_metrics[{idx}].secondary.operator '{dm.secondary.operator}' != '{brief['secondary_operator']}'"
            )
        if abs(dm.secondary.limit - float(brief["secondary_limit_pct"])) > tolerance:
            errors.append(
                f"decision_metrics[{idx}].secondary.limit {dm.secondary.limit} != {brief['secondary_limit_pct']}"
            )

    candidates = metrics_res.get("candidates") or []
    cand_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for c in candidates:
        cand_map.setdefault((c["ad_variant_id"], c["scope"]["scope_id"]), []).append(c)

    scope_map = {s["scope_id"]: s for s in (metrics_res.get("scopes") or [])}
    scope_alloc_totals: dict[str, float] = {}
    quoted_block_usd = overrides.get("quoted_block_usd")
    complete_blocks_only = bool(overrides.get("complete_blocks_only"))

    for idx, item in enumerate(payload.allocations):
        sc_id = item.scope.scope_id
        scope_alloc_totals[sc_id] = scope_alloc_totals.get(sc_id, 0.0) + item.allocation_usd

        if item.allocation_usd <= tolerance:
            continue

        matches = cand_map.get((item.ad_variant_id, sc_id), [])
        if not matches:
            errors.append(
                f"allocations[{idx}] ({item.ad_variant_id}@{sc_id}) has no matching as_of-valid delivery."
            )
            continue

        # Must have at least one eligible, campaign-sourced, confirmed, guardrail-passing candidate
        valid_cands = [
            c
            for c in matches
            if c["scope_eligible"]
            and c["ad_source"] == "campaign"
            and c["primary"]["status"] == "confirmed"
            and c["secondary"]["status"] == "confirmed"
            and c["secondary"]["meets_limit"] is True
            and c["sample_sufficient"]
        ]
        if not valid_cands:
            c0 = matches[0]
            errors.append(
                f"Cannot fund allocations[{idx}] ({item.ad_variant_id}@{sc_id}): "
                f"eligible={c0['scope_eligible']}, ad_source={c0['ad_source']}, "
                f"primary={c0['primary']['status']}, secondary={c0['secondary']['status']}, "
                f"meets_limit={c0['secondary']['meets_limit']}, sample_ok={c0['sample_sufficient']}."
            )
            continue

        # Check ad_limits cap
        ad_caps = [c["ad_max_spend_usd"] for c in valid_cands if c["ad_max_spend_usd"] is not None]
        if ad_caps:
            min_ad_cap = min(ad_caps)
            if item.allocation_usd > min_ad_cap + tolerance:
                errors.append(
                    f"allocations[{idx}] ({item.ad_variant_id}@{sc_id})=${item.allocation_usd:.2f} "
                    f"exceeds ad_limit max_spend_usd=${min_ad_cap:.2f}."
                )

        if complete_blocks_only and quoted_block_usd and quoted_block_usd > 0:
            rem = item.allocation_usd % quoted_block_usd
            if min(rem, abs(quoted_block_usd - rem)) > 1e-4:
                errors.append(
                    f"allocations[{idx}] ({item.ad_variant_id})=${item.allocation_usd:.2f} violates "
                    f"complete-block rule (${quoted_block_usd})."
                )

    for sc_id, total_sc in scope_alloc_totals.items():
        sc_meta = scope_map.get(sc_id)
        if sc_meta is None:
            errors.append(f"Scope '{sc_id}' does not belong to {case_id}.")
            continue
        if sc_meta.get("eligible") != 1:
            errors.append(f"Scope '{sc_id}' is ineligible (eligible={sc_meta.get('eligible')}).")
        if sc_meta.get("max_spend_usd") is not None:
            cap = float(sc_meta["max_spend_usd"])
            if total_sc > cap + tolerance:
                errors.append(
                    f"Scope '{sc_id}' allocation ${total_sc:.2f} exceeds max_spend_usd ${cap:.2f}."
                )

    shared_ads = set(overrides.get("shared_cap_ads") or [])
    shared_cap_usd = overrides.get("shared_cap_usd")
    shared_cap_date = overrides.get("shared_cap_effective_date")
    if shared_ads and shared_cap_usd is not None:
        cap_active = True
        if shared_cap_date:
            cap_active = date.fromisoformat(str(shared_cap_date)[:10]) <= date.fromisoformat(
                brief["as_of"]
            )
        if cap_active:
            shared_spend = sum(
                item.allocation_usd
                for item in payload.allocations
                if item.ad_variant_id in shared_ads
            )
            if shared_spend > float(shared_cap_usd) + tolerance:
                errors.append(
                    f"Shared cap violated for {sorted(shared_ads)}: "
                    f"allocated ${shared_spend:.2f} > cap ${float(shared_cap_usd):.2f}"
                )

    # Verify source_id grounding against real tool outputs
    valid_source_ids: set[str] = {case_id}
    valid_source_ids.update(metrics_res.get("valid_source_ids") or [])
    valid_source_ids.update(exp_creatives_res.get("valid_source_ids") or [])
    valid_source_ids.update(overrides.get("referenced_delivery_ids") or [])
    valid_source_ids.update(overrides.get("referenced_ab_test_ids") or [])

    for idx, eref in enumerate(payload.evidence_refs):
        if eref.source_id not in valid_source_ids:
            errors.append(
                f"evidence_refs[{idx}] cites unknown source_id '{eref.source_id}' not returned by tools."
            )

    for idx, crec in enumerate(payload.creative_recommendations):
        if crec.source_id is not None and crec.source_id not in valid_source_ids:
            errors.append(
                f"creative_recommendations[{idx}] cites unknown source_id '{crec.source_id}'."
            )

    for idx, comp in enumerate(payload.comparisons):
        if comp.comparison_id is not None and comp.comparison_id not in valid_source_ids:
            errors.append(
                f"comparisons[{idx}] cites unknown comparison_id '{comp.comparison_id}'."
            )

    try:
        csv_row = payload.to_csv_row()
        for col in (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ):
            json.loads(csv_row[col])
    except Exception as exc:
        errors.append(f"CSV JSON serialization check failed: {exc}")

    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        computed_total_allocated_usd=round(total_allocated, 6),
        expected_unallocated_budget_usd=round(max(0.0, budget_usd - total_allocated), 6),
    ).model_dump(mode="json")
