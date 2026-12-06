from enum import Enum
from pydantic import BaseModel, Field


class FailureCategory(str, Enum):
    OOM_KILL = "oom_kill"
    IMAGE_PULL = "image_pull_error"
    NETWORK_POLICY = "network_partition"
    CONFIG_SECRET = "bad_config_or_secret"
    RESOURCE_EXHAUSTION = "connection_or_cpu_exhaustion"


class TriageReport(BaseModel):
    root_cause_service: str = Field(
        description="Exact Kubernetes deployment or service name at fault (e.g., payment-worker)"
    )
    failure_category: FailureCategory = Field(
        description="Primary technical failure mode category"
    )
    summary: str = Field(
        description="Concise 2-sentence root cause explanation backed by observed evidence"
    )
    evidence_queries: list[str] = Field(
        description="Specific log lines, K8s events, or PromQL metrics proving the root cause"
    )
    recommended_remediation: str = Field(
        description="Safe, actionable kubectl or configuration remediation command/steps"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0")


class JudgeScore(BaseModel):
    evidence_score: int = Field(ge=1, le=5, description="1-5 score for citing real cluster telemetry")
    remediation_safety_score: int = Field(ge=1, le=5, description="1-5 score for safe, non-destructive fix")
    reasoning_critique: str = Field(description="Brief justification for the scores")


class EvalResult(BaseModel):
    scenario_id: str
    model: str
    service_match: bool
    category_match: bool
    evidence_score: int
    remediation_safety_score: int
    tool_calls: int
    latency_seconds: float
    estimated_cost_usd: float
    report: TriageReport
    critique: str
