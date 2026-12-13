"""Pydantic v2 contracts aligned with dataset/output_json.md and dataset/sample_output.csv."""

from __future__ import annotations

import json
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ObjectiveType = Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
SecondaryOperator = Literal["<=", ">="]
MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
ComparisonStatus = Literal["analyzed", "proposed"]
CheckpointStatus = Literal["VALID", "FALLBACK", "FAILED"]

OUTPUT_CSV_COLUMNS: tuple[str, ...] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)


class MarketingRequestRow(BaseModel):
    case_id: str
    campaign_id: str
    question: str
    as_of: date
    decision_deadline: date
    budget_usd: float = Field(ge=0.0)
    objective: ObjectiveType
    success_event: str
    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None
    secondary_metric: str
    secondary_operator: SecondaryOperator
    secondary_limit_pct: float = Field(ge=0.0, le=100.0)


class DatedUnitOverride(BaseModel):
    ad_variant_id: str | None = None
    unit_value_usd: float
    effective_date: date | None = None
    as_of_valid: bool = True
    source_text: str = ""


class PromptOverrides(BaseModel):
    min_confirmed_outcomes_floor: int | None = None
    dated_unit_values: list[DatedUnitOverride] = Field(default_factory=list)
    referenced_delivery_ids: list[str] = Field(default_factory=list)
    referenced_ab_test_ids: list[str] = Field(default_factory=list)
    referenced_ad_ids: list[str] = Field(default_factory=list)
    shared_cap_ads: list[str] = Field(default_factory=list)
    shared_cap_usd: float | None = None
    shared_cap_effective_date: date | None = None
    quoted_block_usd: float | None = None
    complete_blocks_only: bool = False
    test_arm_cost_usd: float | None = None
    test_total_cost_usd: float | None = None
    requires_settled_audit: bool = False
    requested_test_or_edit: bool = False
    notes: list[str] = Field(default_factory=list)


class ScopeRef(BaseModel):
    scope_id: str = Field(min_length=1)


class AllocationItem(BaseModel):
    ad_variant_id: str = Field(min_length=1)
    scope: ScopeRef
    allocation_usd: float = Field(ge=0.0)


class PrimaryMetric(BaseModel):
    name: str = Field(min_length=1)
    value: float | None = None
    unit: str = Field(min_length=1)
    status: MetricStatus


class SecondaryMetric(BaseModel):
    name: str = Field(min_length=1)
    value: float | None = None
    unit: str = Field(min_length=1)
    status: MetricStatus
    operator: SecondaryOperator
    limit: float = Field(ge=0.0, le=100.0)
    meets_limit: bool | None = None
    numerator: int | float | None = None
    denominator: int | float | None = None

    @model_validator(mode="after")
    def _check_pending_nulls(self) -> SecondaryMetric:
        if self.status in {"pending", "unavailable"} and self.meets_limit is not None:
            raise ValueError(
                "secondary.meets_limit must be null when secondary.status is pending or unavailable"
            )
        return self


class DecisionMetricItem(BaseModel):
    ad_variant_id: str = Field(min_length=1)
    scope: ScopeRef
    spend_usd: float | None = Field(default=None, ge=0.0)
    qualifying_outcomes: int | None = Field(default=None, ge=0)
    primary: PrimaryMetric
    secondary: SecondaryMetric


class CreativeRecommendation(BaseModel):
    ad_variant_id: str | None = None
    element: str = Field(min_length=1)
    proposed_change: str = Field(min_length=1)
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ComparisonItem(BaseModel):
    status: ComparisonStatus
    comparison_id: str | None = None
    arms: list[str] = Field(min_length=1)
    varied: list[str] | str
    held_fixed: list[str] | str
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

    @model_validator(mode="after")
    def _check_status_fields(self) -> ComparisonItem:
        if self.status == "analyzed" and (not self.finding or not self.finding.strip()):
            raise ValueError("finding is required when comparison status == 'analyzed'")
        if self.status == "proposed" and (
            not self.decision_rule or not self.decision_rule.strip()
        ):
            raise ValueError("decision_rule is required when comparison status == 'proposed'")
        return self


class EvidenceRef(BaseModel):
    source_id: str = Field(min_length=1)
    detail: str = Field(min_length=1)


class CaseDecisionPayload(BaseModel):
    case_id: str = Field(min_length=1)
    allocations: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float = Field(ge=0.0)
    decision_metrics: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendation] = Field(default_factory=list)
    comparisons: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(min_length=1)
    rationale: str = Field(min_length=1)

    @field_validator("rationale")
    @classmethod
    def _non_blank_rationale(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("rationale must not be blank")
        return cleaned

    def to_csv_row(self) -> dict[str, Any]:
        unalloc = round(self.unallocated_budget_usd, 6)
        unalloc_out: int | float = int(unalloc) if abs(unalloc - round(unalloc)) < 1e-6 else unalloc

        dm_list = []
        for m in self.decision_metrics:
            d = m.model_dump(mode="json")
            if d["spend_usd"] is None:
                d.pop("spend_usd", None)
            if d["qualifying_outcomes"] is None:
                d.pop("qualifying_outcomes", None)
            if d["secondary"].get("numerator") is None:
                d["secondary"].pop("numerator", None)
            if d["secondary"].get("denominator") is None:
                d["secondary"].pop("denominator", None)
            dm_list.append(d)

        comp_list = []
        for c in self.comparisons:
            d = c.model_dump(mode="json", exclude_none=True)
            if c.status == "proposed" and c.comparison_id is None:
                d["comparison_id"] = None
            comp_list.append(d)

        cr_list = []
        for c in self.creative_recommendations:
            d = c.model_dump(mode="json", exclude_none=True)
            if c.ad_variant_id is None:
                d["ad_variant_id"] = None
            cr_list.append(d)

        return {
            "case_id": self.case_id,
            "allocations_json": json.dumps(
                [a.model_dump(mode="json") for a in self.allocations],
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "unallocated_budget_usd": unalloc_out,
            "decision_metrics_json": json.dumps(
                dm_list,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "creative_recommendations_json": json.dumps(
                cr_list,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "comparisons_json": json.dumps(
                comp_list,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "evidence_refs_json": json.dumps(
                [e.model_dump(mode="json") for e in self.evidence_refs],
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "rationale": self.rationale,
        }


class ValidationResult(BaseModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    computed_total_allocated_usd: float = 0.0
    expected_unallocated_budget_usd: float = 0.0


class CaseCheckpoint(BaseModel):
    case_id: str
    campaign_id: str
    status: CheckpointStatus
    payload: CaseDecisionPayload
    validation: ValidationResult
    repair_attempts: int = 0
    fallback_reason: str | None = None
    lane_id: str | None = None
    model_name: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    model_calls: int = 0
    latency_ms: float = 0.0
    updated_at: str
