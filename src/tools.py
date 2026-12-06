import os
import requests
from kubernetes import client, config
from langchain_core.tools import tool


def _load_k8s():
    try:
        config.load_kube_config()
    except config.ConfigException:
        config.load_incluster_config()


@tool
def get_failing_pods(namespace: str = "prod") -> str:
    """Inspect all pods in a Kubernetes namespace, including phase, restart counts, and container termination/waiting reasons."""
    _load_k8s()
    v1 = client.CoreV1Api()
    pods = v1.list_namespaced_pod(namespace=namespace).items
    lines = []
    for p in pods:
        statuses = []
        for cs in p.status.container_statuses or []:
            state_str = "running"
            if cs.state.waiting:
                state_str = f"waiting:{cs.state.waiting.reason} ({cs.state.waiting.message})"
            elif cs.state.terminated:
                state_str = f"terminated:{cs.state.terminated.reason} exit={cs.state.terminated.exit_code}"
            elif cs.last_state and cs.last_state.terminated:
                state_str = (
                    f"running (last_terminated:{cs.last_state.terminated.reason} "
                    f"exit={cs.last_state.terminated.exit_code})"
                )
            statuses.append(f"{cs.name}[restarts={cs.restart_count}, state={state_str}]")
        lines.append(f"Pod={p.metadata.name} Phase={p.status.phase} Containers={'; '.join(statuses)}")
    return "\n".join(lines) if lines else f"No pods found in namespace {namespace}."


@tool
def get_pod_logs(pod_name: str, namespace: str = "prod", tail_lines: int = 40) -> str:
    """Fetch recent stdout/stderr logs from a specific pod in the namespace."""
    _load_k8s()
    v1 = client.CoreV1Api()
    try:
        return v1.read_namespaced_pod_log(
            name=pod_name, namespace=namespace, tail_lines=tail_lines
        )
    except Exception as e:
        return f"Failed to fetch logs for {pod_name}: {e}"


@tool
def get_k8s_events(namespace: str = "prod") -> str:
    """List recent Kubernetes Warning and Normal events as well as NetworkPolicies in the namespace."""
    _load_k8s()
    v1 = client.CoreV1Api()
    net_v1 = client.NetworkingV1Api()
    events = v1.list_namespaced_event(namespace=namespace).items
    event_lines = [
        f"[{e.type}] {e.involved_object.kind}/{e.involved_object.name}: {e.reason} - {e.message}"
        for e in events[-20:]
    ]
    policies = net_v1.list_namespaced_network_policy(namespace=namespace).items
    pol_lines = [f"NetworkPolicy/{p.metadata.name} spec={p.spec.to_dict()}" for p in policies]
    return "EVENTS:\n" + "\n".join(event_lines) + "\n\nNETWORK_POLICIES:\n" + "\n".join(pol_lines)


@tool
def query_prometheus(promql: str) -> str:
    """Execute an instant PromQL query against the local Prometheus instance."""
    prom_url = os.environ.get("PROMETHEUS_URL", "http://localhost:9090")
    try:
        resp = requests.get(
            f"{prom_url}/api/v1/query", params={"query": promql}, timeout=5
        )
        resp.raise_for_status()
        return str(resp.json().get("data", {}).get("result", []))
    except Exception as e:
        return f"Prometheus query failed: {e}"
