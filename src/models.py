from langchain_anthropic import ChatAnthropic
from langchain_litellm import ChatLiteLLM

MODEL_ALIASES: dict[str, str] = {
    "claude": "anthropic/claude-sonnet-4-20250514",
    "claude-sonnet": "anthropic/claude-sonnet-4-20250514",
    "claude-3-5-sonnet": "anthropic/claude-3-5-sonnet-latest",
    "claude-haiku": "anthropic/claude-3-5-haiku-latest",
    "claude-opus": "anthropic/claude-opus-4-20250514",
    "bedrock-claude": "bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
    "gpt-4o": "openai/gpt-4o",
    "gpt-4o-mini": "openai/gpt-4o-mini",
    "ollama": "ollama/qwen2.5:14b",
}


def resolve_model_name(model_name: str) -> str:
    """Resolve friendly aliases (e.g., 'claude', 'bedrock-claude') to provider-qualified IDs."""
    return MODEL_ALIASES.get(model_name.strip().lower(), model_name)


def build_chat_model(model_name: str, temperature: float = 0.0):
    """Instantiate a LangChain chat model with native Anthropic support or LiteLLM routing."""
    resolved = resolve_model_name(model_name)
    if resolved.startswith("anthropic/"):
        anthropic_id = resolved.split("/", 1)[1]
        return ChatAnthropic(model=anthropic_id, temperature=temperature, max_tokens=2048)
    return ChatLiteLLM(model=resolved, temperature=temperature)
