# KubeChaos-Eval

A deterministic, local Kubernetes chaos-injection and AI incident triage evaluation harness.

## Quickstart

1. **Create the local `kind` cluster and observability stack:**
   ```bash
   kind create cluster --config cluster/kind-config.yaml
   docker-compose up -d
   kubectl apply -f cluster/sample-app.yaml
   ```

2. **Install Python dependencies:**
   ```bash
   pip install -e .
   ```

3. **Configure model credentials** (AWS Bedrock, OpenAI, or local Ollama via LiteLLM):
   ```bash
   export AWS_REGION=us-east-1
   # or export OPENAI_API_KEY=sk-...
   ```

4. **Run the evaluation harness across all chaos scenarios:**
   ```bash
   python -m src.runner --model bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0
   ```
