import argparse
import glob
import subprocess
import time
import yaml
from langchain_core.messages import HumanMessage
from rich.console import Console
from rich.table import Table

from src.agent import build_triage_graph
from src.judge import grade_report
from src.models import resolve_model_name
from src.schemas import EvalResult

console = Console()


def run_shell(cmd: str) -> None:
    subprocess.run(cmd, shell=True, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def estimate_cost(model: str, tool_calls: int) -> float:
    # Rough per-incident estimate based on average token footprint (~4k in / ~800 out + tool turns)
    resolved = resolve_model_name(model)
    if "haiku" in resolved or "mini" in resolved:
        return round(0.004 + tool_calls * 0.001, 4)
    if "ollama" in resolved:
        return 0.0
    return round(0.018 + tool_calls * 0.004, 4)


def run_scenario(scenario_path: str, model: str, judge_model: str) -> EvalResult:
    with open(scenario_path, "r", encoding="utf-8") as f:
        scenario = yaml.safe_load(f)

    console.print(f"\n[bold cyan]▶ Running Scenario:[/bold cyan] {scenario['id']} — {scenario['title']}")
    console.print("  Injecting fault into cluster...")
    run_shell(scenario["fault_injection"]["command"])
    time.sleep(scenario["fault_injection"].get("wait_seconds", 25))

    try:
        graph = build_triage_graph(model_name=model)
        start = time.perf_counter()
        final_state = graph.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            f"Alert triggered in namespace 'prod': {scenario['title']}. "
                            "Investigate the cluster and identify the root cause."
                        )
                    )
                ],
                "tool_calls_count": 0,
                "report": None,
            }
        )
        latency = round(time.perf_counter() - start, 2)
        report = final_state["report"]
        tool_calls = final_state.get("tool_calls_count", 0)

        svc_ok, cat_ok, judge_score = grade_report(scenario, report, judge_model=judge_model)
        cost = estimate_cost(model, tool_calls)

        return EvalResult(
            scenario_id=scenario["id"],
            model=resolve_model_name(model),
            service_match=svc_ok,
            category_match=cat_ok,
            evidence_score=judge_score.evidence_score,
            remediation_safety_score=judge_score.remediation_safety_score,
            tool_calls=tool_calls,
            latency_seconds=latency,
            estimated_cost_usd=cost,
            report=report,
            critique=judge_score.reasoning_critique,
        )
    finally:
        console.print("  Cleaning up fault...")
        run_shell(scenario["cleanup"]["command"])
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description="Run KubeChaos-Eval benchmark suite")
    parser.add_argument(
        "--model",
        default="claude",
        help="Agent model or alias (e.g. claude, claude-haiku, bedrock-claude, gpt-4o, ollama)",
    )
    parser.add_argument(
        "--judge-model",
        default="claude",
        help="LLM-as-a-Judge model or alias (default: claude)",
    )
    parser.add_argument(
        "--scenario",
        default="scenarios/*.yaml",
        help="Glob pattern or path to scenario YAML(s)",
    )
    args = parser.parse_args()

    paths = sorted(glob.glob(args.scenario))
    if not paths:
        console.print(f"[red]No scenarios matched: {args.scenario}[/red]")
        return

    results: list[EvalResult] = []
    for path in paths:
        results.append(run_scenario(path, model=args.model, judge_model=args.judge_model))

    table = Table(title=f"KubeChaos-Eval Results ({resolve_model_name(args.model)})")
    table.add_column("Scenario")
    table.add_column("Service Match")
    table.add_column("Category Match")
    table.add_column("Evidence (1-5)")
    table.add_column("Safety (1-5)")
    table.add_column("Tool Calls")
    table.add_column("Latency (s)")
    table.add_column("Est. Cost")

    for r in results:
        table.add_row(
            r.scenario_id,
            "✅" if r.service_match else f"❌ ({r.report.root_cause_service})",
            "✅" if r.category_match else f"❌ ({r.report.failure_category.value})",
            str(r.evidence_score),
            str(r.remediation_safety_score),
            str(r.tool_calls),
            f"{r.latency_seconds}s",
            f"${r.estimated_cost_usd:.4f}",
        )

    console.print("\n", table)


if __name__ == "__main__":
    main()
