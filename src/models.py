import os
from langchain_anthropic import ChatAnthropic
from langchain_litellm import ChatLiteLLM

MODEL_ALIASES = {
    "claude": "claude-sonnet-5-5",
    "claude-sonnet": "claude-sonnet-5-5",
    "claude-4.6": "claude-sonnet-4-6",
    "claude-haiku": "claude-haiku-5-5",
    "claude-opus": "claude-opus-5-5",
    "bedrock-claude": "bedrock/anthropic.claude-sonnet-4-6-v1:0",
    "gpt-4o": "gpt-4o",
    "ollama": "ollama/qwen2.5:14b",
}

def resolve_model_name(model_name: str) -> str:
    return MODEL_ALIASES.get(model_name, model_name)

def build_chat_model(model_name: str, temperature: float = 0.0):
    resolved = resolve_model_name(model_name)

    if resolved.startswith("claude-"):
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        return ChatAnthropic(
            model=resolved,
            max_tokens=4096,
        )

    return ChatLiteLLM(
        model=resolved,
        temperature=temperature,
    )

get_chat_model = build_chat_model
