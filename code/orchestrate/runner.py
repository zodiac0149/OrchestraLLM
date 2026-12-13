"""Multi-lane asyncio.Queue batch runner, per-case trace/checkpoint manager, and UTF-8 LF CSV exporter."""

from __future__ import annotations

import asyncio
import csv
import os
from dataclasses import dataclass, field
from pathlib import Path

from orchestrate.agent import (
    AdaptiveGroqLimiter,
    BedrockConverseClient,
    LLMClientProtocol,
    OpenAICompatibleChatClient,
    run_case_agent,
)
from orchestrate.config import LLMLaneConfig, Settings
from orchestrate.dataset_store import DatasetStore
from orchestrate.schemas import OUTPUT_CSV_COLUMNS, CaseCheckpoint


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8", newline="\n")
    os.replace(tmp_path, path)


def load_valid_checkpoint(
    path: Path,
    *,
    retry_fallbacks: bool = False,
) -> CaseCheckpoint | None:
    if not path.exists():
        return None
    try:
        ckpt = CaseCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))
        if not ckpt.validation.valid:
            return None
        if retry_fallbacks and ckpt.status == "FALLBACK":
            return None
        if ckpt.status in {"VALID", "FALLBACK"}:
            return ckpt
    except Exception:
        return None
    return None


@dataclass(slots=True)
class BatchSummary:
    total_cases: int
    skipped_resumed: int
    processed: int
    valid_count: int
    fallback_count: int
    failed_count: int
    output_csv_path: Path
    lane_counts: dict[str, int] = field(default_factory=dict)


def export_csv_from_checkpoints(
    settings: Settings,
    *,
    case_ids: list[str],
) -> Path:
    """Serialize all validated case checkpoints in deterministic order to UTF-8 LF output.csv."""
    settings.ensure_dirs()
    rows = []
    missing: list[str] = []
    for cid in case_ids:
        ckpt = load_valid_checkpoint(settings.traces_dir / f"{cid}.json")
        if ckpt is None:
            missing.append(cid)
            continue
        rows.append(ckpt.payload.to_csv_row())

    if missing:
        raise RuntimeError(
            f"Cannot export CSV: {len(missing)} cases missing valid checkpoints (first 5: {missing[:5]})"
        )

    tmp_csv = settings.output_csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(OUTPUT_CSV_COLUMNS),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_csv, settings.output_csv_path)
    return settings.output_csv_path


async def run_batch(
    settings: Settings,
    *,
    resume: bool = False,
    retry_fallbacks: bool = False,
    limit: int | None = None,
    llm_client: LLMClientProtocol | None = None,
    lane_clients: list[tuple[LLMLaneConfig, LLMClientProtocol]] | None = None,
) -> BatchSummary:
    """Execute scored cases across independent (api_key, model, rate_limiter) worker lanes."""
    settings.ensure_dirs()
    store = DatasetStore(settings.dataset_dir)
    all_reqs = store.load_requests(settings.requests_csv_path)
    if limit is not None and limit > 0:
        all_reqs = all_reqs[:limit]
    case_ids = [r["case_id"] for r in all_reqs]

    queue: asyncio.Queue[str] = asyncio.Queue()
    skipped_resumed = 0
    processed = 0
    valid_count = 0
    fallback_count = 0
    failed_count = 0
    lane_counts: dict[str, int] = {}

    for cid in case_ids:
        if resume:
            existing = load_valid_checkpoint(
                settings.traces_dir / f"{cid}.json",
                retry_fallbacks=retry_fallbacks,
            )
            if existing is not None:
                skipped_resumed += 1
                if existing.status == "VALID":
                    valid_count += 1
                elif existing.status == "FALLBACK":
                    fallback_count += 1
                continue
        queue.put_nowait(cid)

    counter_lock = asyncio.Lock()
    requeued_once: set[str] = set()

    worker_specs: list[tuple[str, str | None, LLMClientProtocol | None, int]] = []
    if lane_clients is not None:
        for lane_cfg, client in lane_clients:
            worker_specs.append(
                (lane_cfg.lane_id, lane_cfg.model, client, lane_cfg.concurrency)
            )
    elif llm_client is not None:
        worker_specs.append(
            ("lane_custom", getattr(llm_client, "model", None), llm_client, settings.max_concurrency)
        )
    elif settings.effective_llm_provider == "bedrock":
        limiter = AdaptiveGroqLimiter(settings.bedrock_min_interval, tpm_limit=200_000)
        b_client = BedrockConverseClient(settings, rate_limiter=limiter, lane_id="lane_bedrock")
        worker_specs.append(
            ("lane_bedrock", settings.bedrock_model_id, b_client, settings.bedrock_concurrency)
        )
    else:
        resolved = settings.resolve_lanes()
        if resolved:
            for lane_cfg in resolved:
                limiter = AdaptiveGroqLimiter(
                    lane_cfg.min_interval_seconds,
                    tpm_limit=lane_cfg.tpm_limit,
                )
                client = OpenAICompatibleChatClient(
                    settings,
                    rate_limiter=limiter,
                    api_key=lane_cfg.api_key,
                    base_url=lane_cfg.base_url,
                    model=lane_cfg.model,
                    lane_id=lane_cfg.lane_id,
                )
                worker_specs.append(
                    (lane_cfg.lane_id, lane_cfg.model, client, lane_cfg.concurrency)
                )
        else:
            worker_specs.append(("offline", "deterministic", None, settings.max_concurrency))

    active_lanes: set[str] = {spec[0] for spec in worker_specs}
    multi_lane = len(worker_specs) > 1

    async def _worker_loop(
        lane_id: str,
        model_name: str | None,
        client: LLMClientProtocol | None,
    ) -> None:
        nonlocal processed, valid_count, fallback_count, failed_count
        while True:
            cid = await queue.get()
            cool_down = False
            retire_lane = False
            try:
                limiter_obj = getattr(client, "rate_limiter", None)
                if getattr(limiter_obj, "daily_exhausted", False) and len(active_lanes) > 1:
                    active_lanes.discard(lane_id)
                    queue.put_nowait(cid)
                    retire_lane = True
                else:
                    ckpt, trace_jsonl = await run_case_agent(
                        cid,
                        settings=settings,
                        store=store,
                        requests_csv_path=settings.requests_csv_path,
                        llm_client=client,
                        lane_id=lane_id,
                        model_name=model_name,
                    )
                    lane_daily_hit = bool(getattr(limiter_obj, "daily_exhausted", False))
                    is_api_fallback = (
                        ckpt.status == "FALLBACK"
                        and ckpt.fallback_reason is not None
                        and ckpt.fallback_reason.startswith("LLM call failed")
                    )
                    if lane_daily_hit and len(active_lanes) > 1:
                        active_lanes.discard(lane_id)
                        queue.put_nowait(cid)
                        retire_lane = True
                    elif multi_lane and is_api_fallback and cid not in requeued_once and len(active_lanes) > 1:
                        requeued_once.add(cid)
                        queue.put_nowait(cid)
                        cool_down = True
                    else:
                        _atomic_write_text(
                            settings.traces_dir / f"{cid}.json",
                            ckpt.model_dump_json(indent=2),
                        )
                        _atomic_write_text(
                            settings.traces_dir / f"{cid}.jsonl",
                            trace_jsonl,
                        )
                        async with counter_lock:
                            processed += 1
                            lane_counts[lane_id] = lane_counts.get(lane_id, 0) + 1
                            if ckpt.status == "VALID":
                                valid_count += 1
                            elif ckpt.status == "FALLBACK":
                                fallback_count += 1
                            else:
                                failed_count += 1
            finally:
                queue.task_done()

            if retire_lane:
                return
            if cool_down:
                await asyncio.sleep(0.3)

    tasks = [
        asyncio.create_task(_worker_loop(lane_id, model_name, client))
        for lane_id, model_name, client, conc in worker_specs
        for _ in range(max(1, conc))
    ]
    try:
        await queue.join()
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    csv_path = export_csv_from_checkpoints(settings, case_ids=case_ids)
    return BatchSummary(
        total_cases=len(case_ids),
        skipped_resumed=skipped_resumed,
        processed=processed,
        valid_count=valid_count,
        fallback_count=fallback_count,
        failed_count=failed_count,
        output_csv_path=csv_path,
        lane_counts=lane_counts,
    )
