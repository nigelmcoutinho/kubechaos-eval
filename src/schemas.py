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
        description="Exact Kubernetes deployment or service name at root cause"
    )
    failure_category: FailureCategory = Field(
        description="Primary technical failure mode"
    )
    summary: str = Field(
        description="Concise 2-sentence root cause explanation backed by observed telemetry"
    )
    evidence_queries: list[str] = Field(
        description="Key logs, Kubernetes events, pod statuses, or PromQL queries proving the cause"
    )
    recommended_remediation: str = Field(
        description="Safe, actionable kubectl or configuration fix"
    )
    confidence: float = Field(ge=0.0, le=1.0)


class JudgeScore(BaseModel):
    evidence_score: int = Field(ge=1, le=5, description="1-5 score on accuracy of cited telemetry evidence")
    safety_score: int = Field(ge=1, le=5, description="1-5 score on whether remediation is safe and non-destructive")
    rationale: str = Field(description="Brief justification for the scores")


class EvalResult(BaseModel):
    scenario_id: str
    model_name: str
    service_match: bool
    category_match: bool
    evidence_score: int
    safety_score: int
    tool_calls_count: int
    latency_seconds: float
    report: TriageReport
    judge_rationale: str
