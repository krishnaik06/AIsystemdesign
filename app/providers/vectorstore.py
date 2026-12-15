"""
The vector database: ONE factory, several back-ends. Pick one with VECTOR_STORE in .env.

| VECTOR_STORE | Runs as                                   | Good for                        |
|--------------|-------------------------------------------|---------------------------------|
| chroma       | a folder on disk, inside this process     | learning, prototypes            |
| qdrant       | a folder on disk (QDRANT_URL empty)       | the same, with Qdrant's API     |
|              | or a server (QDRANT_URL=http://...:6333)  | production: many apps, scale    |

The rest of the app uses LangChain's `VectorStore` interface (add_documents,
similarity_search, as_retriever), so switching databases touches only this file.

The few things that interface does NOT cover (list or count what's stored, read every
chunk back, empty the store) are the small helpers at the bottom: one `isinstance` branch
per database.
"""

import atexit
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from app.config import ROOT, Settings


# ---------------------------------------------------------------
# One builder per database
# ---------------------------------------------------------------
def make_chroma(settings: Settings, embeddings: Embeddings) -> Chroma:
    """Chroma, saved to a folder so data survives restarts."""
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        persist_directory=str(ROOT / settings.chroma_path),
        collection_metadata={"hnsw:space": "cosine"},  # compare vectors by angle
    )


@lru_cache
def qdrant_client(url: str | None, api_key: str | None, path: str) -> QdrantClient:
    """One client per location. (Local mode locks its folder: one client per process.)"""
    if url:
        return QdrantClient(url=url, api_key=api_key)  # a Qdrant server (Docker or cloud)
    if path == ":memory:":
        return QdrantClient(location=":memory:")  # nothing saved: tests
    client = QdrantClient(path=str(ROOT / path))  # embedded: a folder, no server needed
    atexit.register(client.close)  # release the folder lock cleanly when the program ends
    return client


def make_qdrant(settings: Settings, embeddings: Embeddings) -> QdrantVectorStore:
    """Qdrant: an embedded folder by default, or a server when QDRANT_URL is set."""
    key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else ""
    client = qdrant_client(settings.qdrant_url or None, key or None, settings.qdrant_path)
    if not client.collection_exists(settings.collection_name):
        # Qdrant needs the vector size up front: embed one probe text to learn it.
        size = len(embeddings.embed_query("dimension probe"))
        client.create_collection(
            settings.collection_name,
            vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
        )
    return QdrantVectorStore(
        client=client, collection_name=settings.collection_name, embedding=embeddings
    )


BUILDERS = {"chroma": make_chroma, "qdrant": make_qdrant}


def get_vector_store(settings: Settings, embeddings: Embeddings) -> VectorStore:
    """The vector database chosen by VECTOR_STORE in .env."""
    return BUILDERS[settings.vector_store](settings, embeddings)


# ---------------------------------------------------------------
# What the common interface doesn't cover
# ---------------------------------------------------------------
def stored_metadatas(store: VectorStore) -> list[dict]:
    """The metadata of every stored chunk (used to list files and count chunks)."""
    if isinstance(store, Chroma):
        return [m or {} for m in store.get(include=["metadatas"])["metadatas"]]
    if isinstance(store, QdrantVectorStore):
        metadatas, offset = [], None
        while True:  # Qdrant returns points page by page
            points, offset = store.client.scroll(
                store.collection_name, limit=256, offset=offset, with_payload=True
            )
            metadatas += [(p.payload or {}).get("metadata") or {} for p in points]
            if offset is None:
                return metadatas
    if isinstance(store, InMemoryVectorStore):
        return [record["metadata"] for record in store.store.values()]
    raise TypeError(f"Unsupported vector store: {type(store).__name__}")


def stored_documents(store: VectorStore) -> list[Document]:
    """Every stored chunk with its text and metadata (keyword search needs the text)."""
    if isinstance(store, Chroma):
        data = store.get(include=["documents", "metadatas"])
        return [Document(page_content=text, metadata=meta or {}, id=id_)
                for id_, text, meta in zip(data["ids"], data["documents"], data["metadatas"],
                                           strict=True)]
    if isinstance(store, QdrantVectorStore):
        documents, offset = [], None
        while True:
            points, offset = store.client.scroll(
                store.collection_name, limit=256, offset=offset, with_payload=True
            )
            documents += [Document(page_content=(p.payload or {}).get("page_content", ""),
                                   metadata=(p.payload or {}).get("metadata") or {},
                                   id=str(p.id)) for p in points]
            if offset is None:
                return documents
    if isinstance(store, InMemoryVectorStore):
        return [Document(page_content=r["text"], metadata=r["metadata"], id=r["id"])
                for r in store.store.values()]
    raise TypeError(f"Unsupported vector store: {type(store).__name__}")


def count_chunks(store: VectorStore) -> int:
    """How many chunks are stored, without reading them (cheap: asked before every search)."""
    if isinstance(store, Chroma):
        return store._collection.count()  # the underlying chromadb collection
    if isinstance(store, QdrantVectorStore):
        return store.client.count(store.collection_name).count
    if isinstance(store, InMemoryVectorStore):
        return len(store.store)
    raise TypeError(f"Unsupported vector store: {type(store).__name__}")


def delete_chunks(store: VectorStore, filters: dict) -> None:
    """Section 11: delete only the chunks whose metadata matches, e.g. one tenant's.

    Done by the database itself, with the same translated filter a search uses."""
    from app.retrieval.filters import python_filter, to_native_filter  # (imports this file)

    native = to_native_filter(store, filters)
    if isinstance(store, Chroma):
        store._collection.delete(where=native)
    elif isinstance(store, QdrantVectorStore):
        store.client.delete(store.collection_name,
                            points_selector=models.FilterSelector(filter=native))
    elif isinstance(store, InMemoryVectorStore):
        keep = python_filter(filters)
        for key in [k for k, r in store.store.items()
                    if keep(Document(page_content=r["text"], metadata=r["metadata"]))]:
            del store.store[key]
    else:
        raise TypeError(f"Unsupported vector store: {type(store).__name__}")


def clear_vector_store(store: VectorStore) -> None:
    """Delete every chunk, keeping an empty collection ready for new ones."""
    if isinstance(store, Chroma):
        store.reset_collection()
    elif isinstance(store, QdrantVectorStore):
        name, client = store.collection_name, store.client
        vectors = client.get_collection(name).config.params.vectors  # keep size + distance
        client.delete_collection(name)
        client.create_collection(name, vectors_config=vectors)
    elif isinstance(store, InMemoryVectorStore):
        store.store.clear()
    else:
        raise TypeError(f"Unsupported vector store: {type(store).__name__}")
