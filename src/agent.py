from typing import Annotated, TypedDict
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from src.models import build_chat_model
from src.schemas import TriageReport
from src.tools import get_failing_pods, get_pod_logs, query_prometheus, get_k8s_events

MAX_TOOL_CALLS = 8

SYSTEM_PROMPT = (
    "You are an expert Staff Site Reliability Engineer investigating a live Kubernetes production incident. "
    "Use the provided read-only Kubernetes and Prometheus tools to isolate the exact root-cause service, "
    "identify the technical failure mode, and gather concrete telemetry evidence before producing your final diagnosis."
)


class AgentState(TypedDict):
    messages: Annotated[list, lambda x, y: x + y]
    tool_calls_count: int
    report: TriageReport | None


TOOLS = [get_failing_pods, get_pod_logs, query_prometheus, get_k8s_events]


def build_triage_graph(model_name: str = "claude"):
    llm = build_chat_model(model_name=model_name, temperature=0.0)
    llm_with_tools = llm.bind_tools(TOOLS)
    structured_llm = llm.with_structured_output(TriageReport)

    def investigator(state: AgentState):
        messages = state["messages"]
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)

        response = llm_with_tools.invoke(messages)
        calls = len(response.tool_calls) if getattr(response, "tool_calls", None) else 0
        return {
            "messages": [response],
            "tool_calls_count": state.get("tool_calls_count", 0) + calls,
        }

    def should_continue(state: AgentState):
        last_msg = state["messages"][-1]
        has_calls = bool(getattr(last_msg, "tool_calls", None))
        if has_calls and state.get("tool_calls_count", 0) <= MAX_TOOL_CALLS:
            return "tools"
        return "synthesize"

    def synthesize(state: AgentState):
        messages = list(state["messages"])
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

        # Anthropic requires every tool_use block in the last AIMessage to be followed by matching ToolMessages
        last_msg = messages[-1]
        pending_calls = getattr(last_msg, "tool_calls", None) or []
        for tc in pending_calls:
            messages.append(
                ToolMessage(
                    tool_call_id=tc["id"],
                    content="Tool call skipped: maximum investigation tool budget reached. Synthesize from gathered evidence.",
                )
            )

        messages.append(
            HumanMessage(
                content="Produce the final TriageReport based strictly on the telemetry and Kubernetes evidence gathered above."
            )
        )
        report = structured_llm.invoke(messages)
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
