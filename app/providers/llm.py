from langchain_openai import ChatOpenAI

from app.config import Settings


def get_llm(settings: Settings) -> ChatOpenAI:
    """The chat model used everywhere in DocuMind."""
    if (
        settings.openrouter_api_key is None
        or not settings.openrouter_api_key.get_secret_value().strip()
    ):
        raise ValueError("OPENROUTER_API_KEY is not set")

    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.temperature,
        api_key=settings.openrouter_api_key.get_secret_value(),
        base_url=settings.openrouter_base_url,
        max_retries=2,  # retry short network hiccups automatically
    )
