from langchain_openai import OpenAIEmbeddings

from app.config import Settings


def get_embeddings(settings: Settings) -> OpenAIEmbeddings:
    """The embedding model used everywhere in DocuMind (text → vector)."""
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        check_embedding_ctx_length=False,
    )