from langchain_openai import ChatOpenAI

from app.config import Settings


def get_llm(settings: Settings) -> ChatOpenAI:
    """The chat model used everywhere in DocuMind."""
    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.temperature,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        use_responses_api=False,
        max_retries=2,  # retry short network hiccups automatically
    )