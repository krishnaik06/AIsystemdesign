"""
A cached copy of every stored chunk, for the searches that need the TEXT, not the vectors:
BM25 keyword search (hybrid.py) and parent-document expansion (parents.py).

Reading every chunk back from the database on each question would be slow, so we keep a
copy and rebuild it only when the number of stored chunks changes (after an ingest or a
reset). Counting is cheap; reading everything is not.
"""

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from app.providers.vectorstore import count_chunks, stored_documents


class Corpus:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self._documents: list[Document] = []
        self._count = -1  # -1 = never loaded
        self.version = 0  # goes up each time the copy is rebuilt

    def documents(self) -> list[Document]:
        count = count_chunks(self.vector_store)
        if count != self._count:  # something was ingested or deleted: reload
            self._documents = stored_documents(self.vector_store)
            self._count = count
            self.version += 1
        return self._documents
