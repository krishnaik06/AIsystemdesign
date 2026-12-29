"""
Section 1 · A complete RAG chatbot in ONE file, with LangChain.

    load → chunk → embed + store → retrieve → generate

Intentionally simple: hard-coded settings, an in-memory vector store,
everything in one place. Next we refactor it into the modular app/ package.

Run:  uv run python sections/01-basic-rag/naive_rag.py
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

sys.stdout.reconfigure(encoding="utf-8")  # print emojis safely on Windows consoles

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY is not set")
openrouter_base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-super-vl:free"),
    temperature=0,
    api_key=openrouter_api_key,
    base_url=openrouter_base_url,
)
embeddings = OpenAIEmbeddings(
    model=os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small"),
    api_key=openrouter_api_key,
    base_url=openrouter_base_url,
)

# 1. LOAD: read every markdown file into LangChain Documents
documents = []
for path in sorted((ROOT / "data" / "sample").glob("*.md")):
    documents.append(Document(path.read_text(encoding="utf-8"), metadata={"source": path.name}))
print(f"Loaded {len(documents)} documents")

# 2. CHUNK: split into ~800-character pieces that overlap a little
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
chunks = splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks")

# 3. EMBED + STORE: every chunk becomes a vector in an in-memory store
vector_store = InMemoryVectorStore.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
print("Stored vectors\n")

# 4. PROMPT: the "augment" step
prompt = ChatPromptTemplate.from_template(
    """Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}"""
)


# 5. RETRIEVE + GENERATE
def ask(question: str) -> str:
    docs = retriever.invoke(question)
    context = "\n\n---\n\n".join(doc.page_content for doc in docs)
    return (prompt | llm).invoke({"context": context, "question": question}).content


print("Ask about the Northwind Labs documents (type 'exit' to quit)")
while (question := input("\nYou: ").strip()).lower() not in {"exit", "quit"}:
    if question:
        print(f"Bot: {ask(question)}")
