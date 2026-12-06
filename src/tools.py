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
    """List all pods in the namespace with their phase, restart counts, and container waiting/terminated reasons."""
    _load_k8s()
    v1 = client.CoreV1Api()
    pods = v1.list_namespaced_pod(namespace=namespace).items
    if not pods:
        return f"No pods found in namespace '{namespace}'."

    lines = []
    for pod in pods:
        name = pod.metadata.name
        phase = pod.status.phase
        statuses = pod.status.container_statuses or []
        details = []
        for cs in statuses:
            state_str = "running"
            if cs.state.waiting:
                state_str = f"waiting({cs.state.waiting.reason}: {cs.state.waiting.message})"
            elif cs.state.terminated:
                state_str = f"terminated({cs.state.terminated.reason}, exit={cs.state.terminated.exit_code})"
            elif cs.last_state and cs.last_state.terminated:
                state_str = (
                    f"running (last_terminated={cs.last_state.terminated.reason}, "
                    f"exit={cs.last_state.terminated.exit_code})"
                )
            details.append(f"{cs.name}[restarts={cs.restart_count}, state={state_str}]")
        lines.append(f"- {name}: phase={phase} | {', '.join(details)}")
    return "\n".join(lines)


@tool
def get_pod_logs(pod_name: str, namespace: str = "prod", tail_lines: int = 40) -> str:
    """Fetch recent stdout/stderr logs from a pod (falls back to previous container logs if crashed)."""
    _load_k8s()
    v1 = client.CoreV1Api()
    try:
        logs = v1.read_namespaced_pod_log(
            name=pod_name, namespace=namespace, tail_lines=tail_lines, previous=False
        )
        if not logs.strip():
            logs = v1.read_namespaced_pod_log(
                name=pod_name, namespace=namespace, tail_lines=tail_lines, previous=True
            )
        return logs[-4000:] if logs else "(empty logs)"
    except Exception as exc:
        try:
            prev = v1.read_namespaced_pod_log(
                name=pod_name, namespace=namespace, tail_lines=tail_lines, previous=True
            )
            return f"[previous container logs]\n{prev[-4000:]}"
        except Exception:
            return f"Error fetching logs for {pod_name}: {exc}"


@tool
def get_k8s_events(namespace: str = "prod") -> str:
    """Fetch recent Kubernetes Warning and Normal events and NetworkPolicies in the namespace."""
    _load_k8s()
    v1 = client.CoreV1Api()
    net_v1 = client.NetworkingV1Api()

    events = v1.list_namespaced_event(namespace=namespace).items
    events.sort(key=lambda e: e.last_timestamp or e.event_time or "", reverse=True)
    event_lines = [
        f"[{e.type}] {e.involved_object.kind}/{e.involved_object.name}: {e.reason} - {e.message}"
        for e in events[:20]
    ]

    netpols = net_v1.list_namespaced_network_policy(namespace=namespace).items
    np_lines = [
        f"NetworkPolicy/{np.metadata.name}: podSelector={np.spec.pod_selector.match_labels}, "
        f"policyTypes={np.spec.policy_types}, egress={np.spec.egress}"
        for np in netpols
    ]

    output = "=== Recent Events ===\n" + ("\n".join(event_lines) or "None")
    if np_lines:
        output += "\n\n=== Active NetworkPolicies ===\n" + "\n".join(np_lines)
    return output


@tool
def query_prometheus(promql: str) -> str:
    """Run an instant PromQL query against the local Prometheus instance."""
    prom_url = os.getenv("PROMETHEUS_URL", "http://localhost:9090")
    try:
        resp = requests.get(f"{prom_url}/api/v1/query", params={"query": promql}, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        results = data.get("data", {}).get("result", [])
        if not results:
            return f"PromQL '{promql}' returned 0 series."
        return str(results[:10])
    except Exception as exc:
        return f"Prometheus query failed: {exc}"
