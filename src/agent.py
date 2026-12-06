from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_litellm import ChatLiteLLM
from src.schemas import TriageReport
from src.tools import get_failing_pods, get_pod_logs, query_prometheus, get_k8s_events

SYSTEM_PROMPT = (
    "You are a Staff Site Reliability Engineer investigating a live Kubernetes production incident "
    "in namespace 'prod'. Use your read-only Kubernetes and Prometheus tools to trace symptoms back "
    "to the true upstream root-cause service (do not stop at downstream 502 symptoms). "
    "Gather concrete evidence before producing your final structured TriageReport."
)

TOOLS = [get_failing_pods, get_pod_logs, query_prometheus, get_k8s_events]
MAX_TOOL_CALLS = 8


class AgentState(TypedDict):
    messages: Annotated[list, lambda x, y: x + y]
    tool_calls_count: int
    report: TriageReport | None


def build_triage_graph(model_name: str = "bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0"):
    llm = ChatLiteLLM(model=model_name, temperature=0.0)
    llm_with_tools = llm.bind_tools(TOOLS)
    structured_llm = llm.with_structured_output(TriageReport)

    def investigator(state: AgentState):
        if state.get("tool_calls_count", 0) >= MAX_TOOL_CALLS:
            return {
                "messages": [
                    ("user", "Tool call budget reached. Synthesize your final TriageReport now.")
                ]
            }
        response = llm_with_tools.invoke(state["messages"])
        calls = len(response.tool_calls) if hasattr(response, "tool_calls") else 0
        return {
            "messages": [response],
            "tool_calls_count": state.get("tool_calls_count", 0) + calls,
        }

    def should_continue(state: AgentState):
        last_msg = state["messages"][-1]
        if (
            hasattr(last_msg, "tool_calls")
            and last_msg.tool_calls
            and state["tool_calls_count"] <= MAX_TOOL_CALLS
        ):
            return "tools"
        return "synthesize"

    def synthesize(state: AgentState):
        prompt = state["messages"] + [
            (
                "user",
                "Produce the final TriageReport JSON based strictly on the evidence gathered.",
            )
        ]
        report = structured_llm.invoke(prompt)
        return {"report": report}

    graph = StateGraph(AgentState)
    graph.add_node("investigator", investigator)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_node("synthesize", synthesize)

    graph.set_entry_point("investigator")
    graph.add_conditional_edges(
        "investigator", should_continue, {"tools": "tools", "synthesize": "synthesize"}
    )
    graph.add_edge("tools", "investigator")
    graph.add_edge("synthesize", END)

    return graph.compile()
