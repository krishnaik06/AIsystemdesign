from langchain_openai import ChatOpenAI

from app.config import Settings


def get_llm(settings: Settings, model: str | None = None) -> ChatOpenAI:
    """The chat model used everywhere in DocuMind (`model`: another one, e.g. VISION_MODEL)."""
    if (
        settings.openrouter_api_key is None
        or not settings.openrouter_api_key.get_secret_value().strip()
    ):
        raise ValueError("OPENROUTER_API_KEY is not set")
    return ChatOpenAI(
        model=model or settings.llm_model,
        temperature=settings.temperature,
        api_key=settings.openrouter_api_key.get_secret_value(),
        base_url=settings.openrouter_base_url,
        max_retries=2,  # retry short network hiccups automatically
        # Section 15: the longest answer it may write (output tokens cost 4× input ones)
        max_tokens=settings.max_answer_tokens or None,
    )
