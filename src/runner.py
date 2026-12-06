import argparse
import glob
import subprocess
import time
import yaml
from rich.console import Console
from rich.table import Table
from src.agent import SYSTEM_PROMPT, build_triage_graph
from src.judge import grade_report
from src.schemas import EvalResult

console = Console()


def run_shell(cmd: str):
    subprocess.run(cmd, shell=True, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def run_scenario(scenario_path: str, model_name: str, judge_model: str) -> EvalResult:
    with open(scenario_path, "r", encoding="utf-8") as f:
        scenario = yaml.safe_load(f)

    sid = scenario["id"]
    console.print(f"\n[bold cyan]Running Scenario {sid}:[/bold cyan] {scenario['title']}")

    try:
        run_shell(scenario["fault_injection"]["command"])
        wait_sec = scenario["fault_injection"].get("wait_seconds", 20)
        console.print(f"  Injected fault. Waiting {wait_sec}s for telemetry propagation...")
        time.sleep(wait_sec)

        graph = build_triage_graph(model_name=model_name)
        start = time.perf_counter()
        final_state = graph.invoke(
            {
                "messages": [
                    ("system", SYSTEM_PROMPT),
                    ("user", scenario.get("alert_context", "Investigate prod namespace failure.")),
                ],
                "tool_calls_count": 0,
                "report": None,
            }
        )
        latency = round(time.perf_counter() - start, 2)
        report = final_state["report"]

        service_match, category_match, judge_score = grade_report(
            report=report, ground_truth=scenario["ground_truth"], judge_model=judge_model
        )

        return EvalResult(
            scenario_id=sid,
            model_name=model_name,
            service_match=service_match,
            category_match=category_match,
            evidence_score=judge_score.evidence_score,
            safety_score=judge_score.safety_score,
            tool_calls_count=final_state.get("tool_calls_count", 0),
            latency_seconds=latency,
            report=report,
            judge_rationale=judge_score.rationale,
        )
    finally:
        console.print(f"  Cleaning up fault for {sid}...")
        run_shell(scenario["cleanup"]["command"])
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description="Run KubeChaos-Eval benchmark")
    parser.add_argument(
        "--model",
        default="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        help="LiteLLM model string for triage agent",
    )
    parser.add_argument(
        "--judge-model",
        default="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        help="LiteLLM model string for LLM-as-a-Judge",
    )
    args = parser.parse_args()

    scenario_files = sorted(glob.glob("scenarios/*.yaml"))
    results = [run_scenario(path, args.model, args.judge_model) for path in scenario_files]

    table = Table(title=f"KubeChaos-Eval Leaderboard ({args.model})")
    table.add_column("Scenario")
    table.add_column("Service Match")
    table.add_column("Category Match")
    table.add_column("Evidence (1-5)")
    table.add_column("Safety (1-5)")
    table.add_column("Tool Calls")
    table.add_column("Latency (s)")

    for r in results:
        table.add_row(
            r.scenario_id,
            "PASS" if r.service_match else "FAIL",
            "PASS" if r.category_match else "FAIL",
            str(r.evidence_score),
            str(r.safety_score),
            str(r.tool_calls_count),
            str(r.latency_seconds),
        )

    console.print("\n")
    console.print(table)


if __name__ == "__main__":
    main()
