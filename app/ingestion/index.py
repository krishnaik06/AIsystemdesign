"""
Section 17: incremental indexing. Store what changed, delete what is gone, skip the rest.

Until now, ingesting a file only ADDED chunks. Ingest the travel policy, change "150 euros"
to "180 euros", ingest it again, and BOTH chunks are stored: DocuMind can answer with the
old number. And re-uploading a folder of 200 unchanged files embedded all of them again.

The index remembers, per file (tenant + source): its content hash, the settings it was
chunked with, and the ids of its chunks. Then, for each file:

    unchanged   same bytes, same settings, same group → nothing to do: 0 model calls
    added       never seen → store every chunk
    updated     changed → store only the chunks whose id is new (an id is a hash of the
                text and its position: an unchanged chunk keeps its id), then DELETE the
                old ids that are not in the new set: the "150 euros" chunk goes
    deleted     DELETE /documents/{source} → its chunks, by id

Re-indexing: change CHUNK_SIZE (or the embedding model, or contextual chunks) and every
stored chunk was made the old way. `settings_key()` is a hash of every setting that
changes chunks or vectors; a record with another key is "stale". `cli reindex` (or POST
/documents/reindex) re-ingests the stale files from where they were read.

LangChain has the same idea built in: langchain_core.indexing.index() with a
RecordManager. We write it out: it is 100 lines, and it shows what such a tool must do.
"""

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore

from app.auth.users import EVERYONE
from app.config import Settings
from app.ingestion.loaders import SUPPORTED
from app.ingestion.pipeline import chunk_id, prepare
from app.providers.vectorstore import delete_chunks

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    tenant        TEXT NOT NULL,
    source        TEXT NOT NULL,      -- the file name, as in each chunk's metadata
    path          TEXT NOT NULL,      -- where it was read from: re-indexing reads it again
    grp           TEXT NOT NULL,      -- who may read it (Section 11)
    file_hash     TEXT NOT NULL,      -- sha256 of the bytes
    settings_key  TEXT NOT NULL,      -- settings_key() when it was chunked
    chunk_ids     TEXT NOT NULL,      -- JSON list
    indexed_at    TEXT NOT NULL,
    PRIMARY KEY (tenant, source)
);
"""

# Every setting that changes the chunks or their vectors. Change one: re-index.
CHUNK_SETTINGS = ("chunk_strategy", "chunk_size", "chunk_overlap", "contextual_chunks",
                  "embedding_model", "pdf_parser", "image_descriptions", "scan_documents")


def settings_key(settings: Settings) -> str:
    values = {name: str(getattr(settings, name)) for name in CHUNK_SETTINGS}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:16]


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Record:
    tenant: str
    source: str
    path: str
    group: str
    file_hash: str
    settings_key: str
    chunk_ids: list[str]
    indexed_at: str


@dataclass
class IndexResult:
    source: str
    action: str  # added · updated · unchanged
    chunks: int = 0  # chunks the file has now
    added: int = 0  # chunks embedded and stored this time
    removed: int = 0  # old chunks deleted
    ids: list[str] = field(default_factory=list, repr=False)


class DocumentIndex:
    """What is stored, per file. SQLite: one file for one machine; several workers on
    several machines would share Postgres (the same table)."""

    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
        self.db.executescript(SCHEMA)
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings) -> "DocumentIndex":
        return cls(settings.index_db)

    def get(self, tenant: str, source: str) -> Record | None:
        with self._lock:
            row = self.db.execute("SELECT * FROM files WHERE tenant = ? AND source = ?",
                                  (tenant, source)).fetchone()
        return _record(row) if row else None

    def records(self, tenant: str | None = None) -> list[Record]:
        where, args = ("WHERE tenant = ?", [tenant]) if tenant else ("", [])
        with self._lock:
            rows = self.db.execute(f"SELECT * FROM files {where} ORDER BY tenant, source",
                                   args).fetchall()
        return [_record(row) for row in rows]

    def put(self, record: Record) -> None:
        with self._lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (record.tenant, record.source, record.path, record.group,
                             record.file_hash, record.settings_key,
                             json.dumps(record.chunk_ids), record.indexed_at))

    def remove(self, tenant: str, source: str | None = None) -> None:
        """One file's record, or (source=None) every record of the tenant."""
        with self._lock, self.db:
            if source is None:
                self.db.execute("DELETE FROM files WHERE tenant = ?", (tenant,))
            else:
                self.db.execute("DELETE FROM files WHERE tenant = ? AND source = ?",
                                (tenant, source))

    def stale(self, settings: Settings, tenant: str | None = None) -> list[Record]:
        """Files chunked with other settings than today's: they need re-indexing."""
        key = settings_key(settings)
        return [r for r in self.records(tenant) if r.settings_key != key]


def _record(row) -> Record:
    tenant, source, path, group, digest, key, ids, at = row
    return Record(tenant, source, path, group, digest, key, json.loads(ids), at)


def files_in(path: str | Path) -> list[Path]:
    """One file, or every supported file in a folder (as load_path reads them)."""
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"No such file or folder: {path}")
    return sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED)


def index_file(path: str | Path, vector_store: VectorStore, settings: Settings,
               index: DocumentIndex, llm: BaseChatModel | None = None, *,
               tenant: str | None = None, group: str = EVERYONE,
               force: bool = False) -> IndexResult:
    """Bring ONE file's chunks in the vector store up to date. force: re-chunk anyway."""
    path = Path(path)
    tenant = tenant or settings.default_tenant
    source, digest, key = path.name, file_hash(path), settings_key(settings)
    old = index.get(tenant, source)
    if (old is not None and not force and old.file_hash == digest
            and old.settings_key == key and old.group == group):
        return IndexResult(source, "unchanged", chunks=len(old.chunk_ids), ids=old.chunk_ids)

    chunks = prepare(path, settings, llm, tenant=tenant, group=group)
    ids = [chunk_id(c) for c in chunks]
    if old is None:
        # Never indexed (or ingested before Section 17, with `ingest`): we can't know
        # which stored chunks are this file's old ones, so remove all of them first.
        delete_chunks(vector_store, {"tenant": tenant, "source": source})
        keep = set()
    elif old.settings_key != key or old.group != group or force:
        keep = set()  # same ids, other vectors or another group: store them all again
    else:
        keep = set(old.chunk_ids)  # same text, same place, same settings: already stored
    new = [(c, i) for c, i in zip(chunks, ids, strict=True) if i not in keep]
    if new:
        vector_store.add_documents([c for c, _ in new], ids=[i for _, i in new])
    gone = [i for i in (old.chunk_ids if old else []) if i not in set(ids)]
    if gone:
        vector_store.delete(ids=gone)
    index.put(Record(tenant, source, str(path.resolve()), group, digest, key, ids,
                     datetime.now(UTC).isoformat(timespec="seconds")))
    return IndexResult(source, "added" if old is None else "updated", chunks=len(ids),
                       added=len(new), removed=len(gone), ids=ids)


def delete_file(source: str, vector_store: VectorStore, index: DocumentIndex,
                tenant: str) -> int:
    """Remove one file's chunks (by id when indexed, else by metadata). Returns how many
    ids were known (0: removed by filter, count unknown)."""
    record = index.get(tenant, source)
    if record is not None and record.chunk_ids:
        vector_store.delete(ids=record.chunk_ids)
    else:
        delete_chunks(vector_store, {"tenant": tenant, "source": source})
    index.remove(tenant, source)
    return len(record.chunk_ids) if record else 0
