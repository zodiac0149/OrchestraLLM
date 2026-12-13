"""Runtime configuration for HackerRank Orchestrate December 2026 agent."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

_LANE_KEY_RE = re.compile(r"^LLM_LANE_(\d+)_API_KEY$")


def _load_env_files(code_dir: Path, repo_root: Path) -> None:
    for candidate in (
        code_dir / ".env",
        repo_root / ".env",
        repo_root.parent / ".env",
    ):
        if candidate.exists():
            load_dotenv(candidate, override=False)


@dataclass(slots=True)
class LLMLaneConfig:
    lane_id: str
    api_key: str
    base_url: str
    model: str
    concurrency: int = 3
    min_interval_seconds: float = 0.5
    tpm_limit: int = 7500


def _load_numbered_lanes(
    *,
    default_base_url: str,
    default_model: str,
    default_concurrency: int,
    default_min_interval: float,
    default_tpm_limit: int,
) -> list[LLMLaneConfig]:
    indexed: list[tuple[int, str]] = []
    for k, v in os.environ.items():
        m = _LANE_KEY_RE.match(k)
        if m and v and v.strip():
            indexed.append((int(m.group(1)), v.strip()))
    indexed.sort(key=lambda pair: pair[0])

    lanes: list[LLMLaneConfig] = []
    for idx, api_key in indexed:
        base_url = (
            os.getenv(f"LLM_LANE_{idx}_BASE_URL") or default_base_url
        ).strip()
        model = (os.getenv(f"LLM_LANE_{idx}_MODEL") or default_model).strip()
        conc = max(
            1,
            int(os.getenv(f"LLM_LANE_{idx}_CONCURRENCY", str(default_concurrency))),
        )
        interval = max(
            0.0,
            float(os.getenv(f"LLM_LANE_{idx}_MIN_INTERVAL", str(default_min_interval))),
        )
        tpm = max(
            1000,
            int(os.getenv(f"LLM_LANE_{idx}_TPM_LIMIT", str(default_tpm_limit))),
        )
        lanes.append(
            LLMLaneConfig(
                lane_id=f"lane_{idx}",
                api_key=api_key,
                base_url=base_url,
                model=model,
                concurrency=conc,
                min_interval_seconds=interval,
                tpm_limit=tpm,
            )
        )
    return lanes


@dataclass(slots=True)
class Settings:
    repo_root: Path
    code_dir: Path
    dataset_dir: Path
    requests_csv_path: Path
    output_csv_path: Path
    traces_dir: Path
    evaluation_dir: Path
    max_concurrency: int = 3
    llm_min_interval_seconds: float = 0.5
    default_tpm_limit: int = 7500
    llm_provider: str = "auto"
    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-120b"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    bedrock_region: str = "us-east-1"
    bedrock_model_id: str = "us.amazon.nova-pro-v1:0"
    bedrock_concurrency: int = 5
    bedrock_min_interval: float = 0.1
    llm_lanes: list[LLMLaneConfig] = field(default_factory=list)
    llm_timeout_seconds: float = 45.0
    max_llm_retries: int = 3
    max_validator_repairs: int = 2
    max_agent_steps: int = 8
    max_case_tokens: int = 12000
    budget_tolerance: float = 1e-6

    @classmethod
    def from_env(
        cls,
        *,
        repo_root: Path | None = None,
        dataset_dir: Path | None = None,
        requests_csv_path: Path | None = None,
        output_csv_path: Path | None = None,
        traces_dir: Path | None = None,
        evaluation_dir: Path | None = None,
        max_concurrency: int | None = None,
        llm_provider: str | None = None,
        llm_lanes: list[LLMLaneConfig] | None = None,
    ) -> Settings:
        code_dir = Path(__file__).resolve().parent.parent
        root = (repo_root or code_dir.parent).resolve()
        _load_env_files(code_dir, root)

        ds_dir = (dataset_dir or (root / "dataset")).resolve()
        req_csv = (requests_csv_path or (ds_dir / "marketing_requests.csv")).resolve()
        out_csv = (output_csv_path or (root / "output.csv")).resolve()
        tr_dir = (traces_dir or (code_dir / "traces")).resolve()
        ev_dir = (evaluation_dir or (code_dir / "evaluation")).resolve()

        concurrency = max(
            1,
            max_concurrency
            if max_concurrency is not None
            else int(os.getenv("MAX_CONCURRENCY", "3")),
        )
        min_interval = max(
            0.0, float(os.getenv("LLM_MIN_INTERVAL_SECONDS", "0.5"))
        )
        default_tpm = max(
            1000, int(os.getenv("LLM_DEFAULT_TPM_LIMIT", "7500"))
        )
        provider = (llm_provider or os.getenv("LLM_PROVIDER", "auto")).strip().lower()
        groq_key = os.getenv("GROQ_API_KEY") or None
        groq_base = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        openai_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or None

        resolved_lanes = (
            list(llm_lanes)
            if llm_lanes is not None
            else _load_numbered_lanes(
                default_base_url=groq_base,
                default_model=groq_model,
                default_concurrency=concurrency,
                default_min_interval=min_interval,
                default_tpm_limit=default_tpm,
            )
        )

        return cls(
            repo_root=root,
            code_dir=code_dir,
            dataset_dir=ds_dir,
            requests_csv_path=req_csv,
            output_csv_path=out_csv,
            traces_dir=tr_dir,
            evaluation_dir=ev_dir,
            max_concurrency=concurrency,
            llm_min_interval_seconds=min_interval,
            default_tpm_limit=default_tpm,
            llm_provider=provider,
            groq_api_key=groq_key,
            groq_base_url=groq_base,
            groq_model=groq_model,
            openai_api_key=openai_key,
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            bedrock_region=os.getenv("BEDROCK_REGION") or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1",
            bedrock_model_id=os.getenv("BEDROCK_MODEL_ID", "us.amazon.nova-pro-v1:0"),
            bedrock_concurrency=max(1, int(os.getenv("BEDROCK_CONCURRENCY", "5"))),
            bedrock_min_interval=max(0.0, float(os.getenv("BEDROCK_MIN_INTERVAL", "0.1"))),
            llm_lanes=resolved_lanes,
            llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "45")),
            max_llm_retries=max(0, int(os.getenv("MAX_LLM_RETRIES", "3"))),
            max_validator_repairs=max(0, int(os.getenv("MAX_VALIDATOR_REPAIRS", "2"))),
            max_agent_steps=max(2, int(os.getenv("MAX_AGENT_STEPS", "8"))),
            max_case_tokens=max(500, int(os.getenv("MAX_CASE_TOKENS", "12000"))),
        )

    def ensure_dirs(self) -> None:
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.evaluation_dir.mkdir(parents=True, exist_ok=True)
        self.output_csv_path.parent.mkdir(parents=True, exist_ok=True)

    def resolve_lanes(self) -> list[LLMLaneConfig]:
        if self.llm_provider in {"offline", "deterministic", "bedrock"}:
            return []
        if self.llm_lanes and self.llm_provider in {"auto", "groq", "openai"}:
            return list(self.llm_lanes)
        if self.llm_provider == "groq" or (self.llm_provider == "auto" and self.groq_api_key):
            if self.groq_api_key:
                return [
                    LLMLaneConfig(
                        lane_id="lane_groq",
                        api_key=self.groq_api_key,
                        base_url=self.groq_base_url,
                        model=self.groq_model,
                        concurrency=self.max_concurrency,
                        min_interval_seconds=self.llm_min_interval_seconds,
                        tpm_limit=self.default_tpm_limit,
                    )
                ]
            return []
        if self.llm_provider == "openai" or (self.llm_provider == "auto" and self.openai_api_key):
            if self.openai_api_key:
                return [
                    LLMLaneConfig(
                        lane_id="lane_openai",
                        api_key=self.openai_api_key,
                        base_url=self.openai_base_url,
                        model=self.openai_model,
                        concurrency=self.max_concurrency,
                        min_interval_seconds=self.llm_min_interval_seconds,
                        tpm_limit=self.default_tpm_limit,
                    )
                ]
            return []
        return []

    @property
    def effective_llm_provider(self) -> str:
        if self.llm_provider in {"offline", "deterministic"}:
            return "offline"
        if self.llm_provider == "bedrock":
            return "bedrock"
        lanes = self.resolve_lanes()
        if lanes:
            if len(lanes) > 1:
                return "multi_lane"
            if "groq.com" in lanes[0].base_url or self.llm_provider == "groq":
                return "groq"
            return "openai"
        if self.llm_provider in {"groq", "openai"}:
            return self.llm_provider
        return "offline"

    @property
    def active_api_key(self) -> str | None:
        lanes = self.resolve_lanes()
        return lanes[0].api_key if lanes else None

    @property
    def active_base_url(self) -> str:
        lanes = self.resolve_lanes()
        return lanes[0].base_url if lanes else self.openai_base_url

    @property
    def active_model(self) -> str:
        lanes = self.resolve_lanes()
        return lanes[0].model if lanes else self.openai_model
