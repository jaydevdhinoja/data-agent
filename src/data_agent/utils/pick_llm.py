import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

_DEFAULT_MODELS = {
    "low": "gpt-5.6-luna",
    "mid": "gpt-6.1-terra",
    "high": "gpt-6.1-sol",
}


def pick_llm(tier: str) -> str:
    """Return the model ID configured for the requested capability tier."""
    normalized_tier = tier.strip().lower()
    if normalized_tier not in _DEFAULT_MODELS:
        raise ValueError(
            f"Unknown model tier {tier!r}; expected one of: low, mid, high."
        )

    default_model = _DEFAULT_MODELS[normalized_tier]
    env_var = f"DATA_AGENT_LLM_{normalized_tier.upper()}"
    configured_model = os.getenv(env_var)
    if configured_model is None:
        return default_model

    configured_model = configured_model.strip()
    if not configured_model:
        raise ValueError(f"{env_var} must not be empty.")
    return configured_model


def llm_model(tier: str) -> ChatOpenAI:
    """Return a ChatOpenAI instance configured for the requested capability tier."""
    model_id = pick_llm(tier)
    return ChatOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        model=model_id,
        model_kwargs={"reasoning_effort": "none"},
    )
