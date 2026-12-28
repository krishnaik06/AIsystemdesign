from app.config import get_settings
from app.providers.llm import get_llm  # Replace app.llm with your actual LLM file path


def main():
    settings = get_settings()
    llm = get_llm(settings)

    response = llm.invoke("What is RAG in AI? Explain briefly.")

    print("Model:", settings.llm_model)
    print("Response:", response.content)


if __name__ == "__main__":
    main()