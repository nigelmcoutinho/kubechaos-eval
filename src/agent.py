from typing import Annotated, TypedDict
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from src.models import build_chat_model
from src.schemas import TriageReport
from src.tools import get_failing_pods, get_k8s_events, get_pod_logs, query_prometheus

SYSTEM_PROMPT = (
    "You are an expert Site Reliability Engineer triaging an active Kubernetes incident in namespace 'prod'. "
    "Use your tools methodically to inspect failing pods, container exit codes, logs, Kubernetes events, "
    "NetworkPolicies, and Prometheus metrics. Identify the true upstream root-cause service rather than "
    "downstream cascading symptoms. Stop calling tools once you have conclusive evidence."
)

TOOLS = [get_failing_pods, get_pod_logs, get_k8s_events, query_prometheus]
MAX_TOOL_CALLS = 8


class AgentState(TypedDict):
    messages: Annotated[list, lambda x, y: x + y]
    tool_calls_count: int
    report: TriageReport | None


def build_triage_graph(model_name: str = "claude"):
    llm = build_chat_model(model_name=model_name, temperature=0.0)
    llm_with_tools = llm.bind_tools(TOOLS)
    structured_llm = llm.with_structured_output(TriageReport)

    def investigator(state: AgentState):
        if state.get("tool_calls_count", 0) >= MAX_TOOL_CALLS:
            return {
                "messages": [
                    HumanMessage(content="Tool call budget reached. Synthesize your final TriageReport now.")
                ]
            }
        messages = state["messages"]
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)

        response: AIMessage = llm_with_tools.invoke(messages)
        calls = len(response.tool_calls) if getattr(response, "tool_calls", None) else 0
        return {
            "messages": [response],
            "tool_calls_count": state.get("tool_calls_count", 0) + calls,
        }

    def should_continue(state: AgentState):
        last_msg = state["messages"][-1]
        if getattr(last_msg, "tool_calls", None) and state.get("tool_calls_count", 0) <= MAX_TOOL_CALLS:
            return "tools"
        return "synthesize"

    def synthesize(state: AgentState):
        prompt = [SystemMessage(content=SYSTEM_PROMPT)] + list(state["messages"]) + [
            HumanMessage(
                content=(
                    "Based strictly on the telemetry and evidence gathered above, produce the final "
                    "TriageReport structured output."
                )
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
        "investigator",
        should_continue,
        {"tools": "tools", "synthesize": "synthesize"},
    )
    graph.add_edge("tools", "investigator")
    graph.add_edge("synthesize", END)

    return graph.compile()
