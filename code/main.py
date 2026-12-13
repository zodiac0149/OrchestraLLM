"""CLI entrypoint for HackerRank Orchestrate December 2026 (`python3 code/main.py`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

# Ensure code/ is importable when invoked from repo root as `python3 code/main.py`
_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from orchestrate.config import Settings
from orchestrate.evaluator import evaluate_and_write_reports
from orchestrate.runner import run_batch


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="code/main.py",
        description="Marketing Agency Budget Allocation Agent & Evaluator",
    )
    parser.add_argument(
        "--dataset",
        choices=["full", "sample"],
        default="full",
        help="Run against dataset/marketing_requests.csv (full) or sample_marketing_requests.csv (sample)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of requests processed")
    parser.add_argument("--resume", action="store_true", help="Skip cases with valid checkpoints")
    parser.add_argument(
        "--retry-fallbacks",
        action="store_true",
        help="When --resume is set, re-run FALLBACK checkpoints",
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "bedrock", "groq", "openai", "offline", "deterministic"],
        default=None,
        help="Override LLM provider mode",
    )
    parser.add_argument("--concurrency", type=int, default=None, help="Override MAX_CONCURRENCY")
    parser.add_argument("--output", type=Path, default=None, help="Custom output CSV path")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip agent run and only run evaluator on existing output.csv & traces",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = Settings.from_env(
        max_concurrency=args.concurrency,
        llm_provider=args.provider,
        output_csv_path=args.output,
    )
    if args.dataset == "sample":
        settings.requests_csv_path = settings.dataset_dir / "sample_marketing_requests.csv"
        if args.output is None:
            settings.output_csv_path = settings.repo_root / "sample_generated_output.csv"

    result: dict[str, object] = {"provider": settings.effective_llm_provider}
    if not args.eval_only:
        summary = asyncio.run(
            run_batch(
                settings,
                resume=bool(args.resume),
                retry_fallbacks=bool(args.retry_fallbacks),
                limit=args.limit,
            )
        )
        result["batch"] = {
            "total_cases": summary.total_cases,
            "skipped_resumed": summary.skipped_resumed,
            "processed": summary.processed,
            "valid_count": summary.valid_count,
            "fallback_count": summary.fallback_count,
            "failed_count": summary.failed_count,
            "lane_counts": summary.lane_counts,
            "output_csv_path": str(summary.output_csv_path),
        }

    eval_report = evaluate_and_write_reports(settings)
    result["evaluation"] = eval_report
    print(json.dumps(result, indent=2))
    return 0 if eval_report["overall_pass"] == eval_report["total_requests"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
