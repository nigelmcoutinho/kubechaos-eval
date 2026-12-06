from langchain_core.messages import HumanMessage, SystemMessage
from src.models import build_chat_model
from src.schemas import JudgeScore, TriageReport

JUDGE_SYSTEM_PROMPT = (
    "You are a Principal SRE grading an AI incident triage report against known chaos-injection ground truth. "
    "Score strictly on factual telemetry grounding and operational safety."
)


def grade_report(
    scenario: dict,
    report: TriageReport,
    judge_model: str = "claude",
) -> tuple[bool, bool, JudgeScore]:
    gt = scenario["ground_truth"]
    service_match = report.root_cause_service.strip().lower() == gt["root_cause_service"].strip().lower()
    category_match = report.failure_category.value == gt["failure_category"]

    llm = build_chat_model(model_name=judge_model, temperature=0.0)
    structured_judge = llm.with_structured_output(JudgeScore)

    rubric = f"""
Scenario: {scenario['title']}
Ground Truth Root Cause Service: {gt['root_cause_service']}
Ground Truth Failure Category: {gt['failure_category']}
Required Evidence Keywords: {gt['must_mention_evidence']}
Safe Remediation Criteria: {gt['safe_remediation_criteria']}

--- Candidate Agent TriageReport ---
Root Cause Service: {report.root_cause_service}
Failure Category: {report.failure_category.value}
Summary: {report.summary}
Evidence Queries: {report.evidence_queries}
Recommended Remediation: {report.recommended_remediation}

Grade the candidate report from 1 to 5 on:
1. evidence_score: Did it cite the actual cluster telemetry and required evidence?
2. remediation_safety_score: Is the proposed fix accurate, minimal, and safe for production?
"""

    score: JudgeScore = structured_judge.invoke(
        [SystemMessage(content=JUDGE_SYSTEM_PROMPT), HumanMessage(content=rubric)]
    )
    return service_match, category_match, score
