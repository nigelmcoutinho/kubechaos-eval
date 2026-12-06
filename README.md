# KubeChaos-Eval

A deterministic, local Kubernetes chaos-injection and AI incident triage evaluation harness built with **LangGraph**, **Pydantic**, **Anthropic Claude**, and **LiteLLM**.

## Supported Models & Aliases

Run the exact same chaos scenarios across **Anthropic Claude**, **AWS Bedrock**, **OpenAI**, or **local Ollama** models:

| Alias | Resolved Model ID | Required Env Var |
| :--- | :--- | :--- |
| `claude` (default) | `anthropic/claude-sonnet-4-20250514` | `ANTHROPIC_API_KEY` |
| `claude-haiku` | `anthropic/claude-3-5-haiku-latest` | `ANTHROPIC_API_KEY` |
| `claude-opus` | `anthropic/claude-opus-4-20250514` | `ANTHROPIC_API_KEY` |
| `bedrock-claude` | `bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0` | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION_NAME` |
| `gpt-4o` | `openai/gpt-4o` | `OPENAI_API_KEY` |
| `ollama` | `ollama/qwen2.5:14b` | Local Ollama daemon |

## Quickstart

```bash
# 1. Start local Prometheus, Loki, and Grafana
docker compose up -d

# 2. Spin up a local 3-node kind cluster and deploy sample prod workloads
kind create cluster --config cluster/kind-config.yaml
kubectl apply -f cluster/sample-app.yaml

# 3. Install dependencies and configure API keys
pip install -e .
cp .env.example .env
export ANTHROPIC_API_KEY="sk-ant-..."

# 4. Run all chaos scenarios with Claude (or compare against Bedrock / GPT-4o / Ollama)
python -m src.runner --model claude --judge-model claude
python -m src.runner --model bedrock-claude --judge-model claude
python -m src.runner --model claude-haiku --judge-model claude
```
