"""Persist a local corpus and combine cosine and BM25 rankings."""

import json
import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import md5
from math import log1p, sqrt
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from retrieval_graph.knowledge_sources import SourceFile, ocr_sidecar_path, split_source

EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
MIN_DENSE_COSINE = 0.60
MIN_BM25_SCORE = 2.0
RECALL_K = 15
TOP_K = 5
INDEX_VERSION = 3
PAPER_CHUNK_VERSION = 2
RRF_K = 60
SYMBOL_MATCH_WEIGHT = 3.0
TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+(?:[-@.][a-zA-Z0-9_]+)*|[\u3400-\u9fff\U00020000-\U000323af]+")
IDENTIFIER = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
IDENTIFIER_BOUNDARY = re.compile(r"_+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
METRIC_AT_K = re.compile(r"([a-zA-Z][a-zA-Z0-9_]*)@(?:[0-9]+|[kK])")
SCHEMA = """
CREATE TABLE IF NOT EXISTS index_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS source_files (
    id INTEGER PRIMARY KEY,
    source_type TEXT NOT NULL,
    file_path TEXT NOT NULL,
    md5 TEXT NOT NULL,
    UNIQUE (source_type, file_path)
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES source_files(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    metadata TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    vector BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file_id);
CREATE TABLE IF NOT EXISTS postings (
    token TEXT NOT NULL,
    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    frequency INTEGER NOT NULL,
    PRIMARY KEY (token, chunk_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS postings_chunk ON postings(chunk_id);
"""


@dataclass(frozen=True)
class SyncReport:
    """Describe one index refresh and the resulting chunk counts."""

    updated_files: int
    unchanged_files: int
    removed_files: int
    chunks_by_source: dict[str, int]


@dataclass(frozen=True)
class RetrievalResult:
    """Return fused hits alongside the query-level gate scores."""

    hits: list[Document]
    max_dense_cosine: float | None
    max_bm25_score: float
    rejected: bool


def tokenize(text: str) -> Iterator[str]:
    """Keep full terms, add code identifier components, and segment Han text."""
    for token in TOKEN_PATTERN.findall(text):
        if not token[0].isascii() and len(token) > 1:
            yield from (token[index : index + 2] for index in range(len(token) - 1))
            continue
        full = token.casefold()
        yield full
        if match := METRIC_AT_K.fullmatch(token):
            # Metrics constructed in code can contain the name without a fixed cutoff.
            yield match[1].casefold()
        elif IDENTIFIER.fullmatch(token):
            parts = dict.fromkeys(part.casefold() for part in IDENTIFIER_BOUNDARY.split(token) if part)
            yield from (part for part in parts if part != full)


def _normalized_vector(items: list[float]) -> np.ndarray:
    vector = np.asarray(items, dtype="<f4")
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Embedding must have a finite, nonzero norm.")
    normalized: np.ndarray = vector / norm
    return normalized


class HybridKnowledgeStore:
    """Update a transactional SQLite index and query it without network access."""

    def __init__(
        self, directory: Path, encoder: Embeddings, *, model_id: str = EMBEDDING_MODEL
    ) -> None:
        """Open or initialize the index for the configured embedding model."""
        self.path = directory / "index.sqlite3"
        self.encoder = encoder
        self.signature = f"{INDEX_VERSION}:{model_id}"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=60)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection

    def sync(self, sources: Iterable[SourceFile]) -> SyncReport:
        """Reuse unchanged files and atomically install the complete refresh."""
        catalog = list(sources)
        keys = {(source.source_type, source.file_path) for source in catalog}
        if len(keys) != len(catalog):
            raise ValueError("The knowledge base contains duplicate source paths.")

        updated = unchanged = removed = 0
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            setting = connection.execute(
                "SELECT value FROM index_settings WHERE key = 'signature'"
            ).fetchone()
            if setting is None or setting["value"] != self.signature:
                connection.execute("DELETE FROM source_files")
                connection.execute(
                    "INSERT OR REPLACE INTO index_settings VALUES ('signature', ?)", (self.signature,)
                )
            previous = {
                (row["source_type"], row["file_path"]): row
                for row in connection.execute("SELECT * FROM source_files")
            }

            for source in catalog:
                key = (source.source_type, source.file_path)
                content = source.path.read_bytes()
                fingerprint = md5(content, usedforsecurity=False).hexdigest()
                if source.source_type == "paper":
                    fingerprint += f":pdf-v{PAPER_CHUNK_VERSION}"
                    sidecar = ocr_sidecar_path(source.path)
                    if sidecar.is_file():
                        fingerprint += ":" + md5(sidecar.read_bytes(), usedforsecurity=False).hexdigest()
                old = previous.get(key)
                if old is not None and old["md5"] == fingerprint:
                    unchanged += 1
                    continue
                if old is not None:
                    connection.execute("DELETE FROM source_files WHERE id = ?", (old["id"],))
                file_id = connection.execute(
                    "INSERT INTO source_files (source_type, file_path, md5) VALUES (?, ?, ?)",
                    (*key, fingerprint),
                ).lastrowid
                assert file_id is not None
                self._index_file(connection, file_id, split_source(source, content))
                updated += 1

            stale = previous.keys() - keys
            connection.executemany(
                "DELETE FROM source_files WHERE id = ?", ((previous[key]["id"],) for key in stale)
            )
            removed = len(stale)
            counts = dict.fromkeys(("note", "recbole", "paper", "code"), 0)
            counts.update(
                connection.execute(
                    "SELECT source_type, COUNT(chunks.id) FROM source_files "
                    "LEFT JOIN chunks ON source_files.id = chunks.file_id GROUP BY source_type"
                )
            )
        return SyncReport(updated, unchanged, removed, counts)

    def _index_file(
        self, connection: sqlite3.Connection, file_id: int, docs: list[Document]
    ) -> None:
        if not docs:
            return
        vectors = self.encoder.embed_documents([doc.page_content for doc in docs])
        for doc, items in zip(docs, vectors, strict=True):
            vector = _normalized_vector(items)
            tokens = Counter(tokenize(doc.page_content))
            chunk_id = connection.execute(
                "INSERT INTO chunks (file_id, content, metadata, token_count, vector) VALUES (?,?,?,?,?)",
                (
                    file_id, doc.page_content, json.dumps(doc.metadata, ensure_ascii=False),
                    tokens.total(), vector.tobytes(),
                ),
            ).lastrowid
            connection.executemany(
                "INSERT INTO postings (token, chunk_id, frequency) VALUES (?,?,?)",
                ((token, chunk_id, count) for token, count in tokens.items()),
            )

    def search(
        self, question: str, *, limit: int = TOP_K, min_score: float = MIN_DENSE_COSINE
    ) -> tuple[list[Document], float | None]:
        """Return hits and the best cosine, with an optional query-level dense threshold."""
        result = self.retrieve(question, limit=limit, min_dense_cosine=min_score)
        return result.hits, result.max_dense_cosine

    def retrieve(
        self, question: str, *, limit: int = TOP_K, min_dense_cosine: float = MIN_DENSE_COSINE
    ) -> RetrievalResult:
        """Recall each lane independently, apply the query-level gate, and fuse ranks."""
        if limit < 1:
            raise ValueError("Search limit must be positive.")
        with self._connect() as connection:
            connection.execute("BEGIN")
            setting = connection.execute(
                "SELECT value FROM index_settings WHERE key = 'signature'"
            ).fetchone()
            if setting is not None and setting["value"] != self.signature:
                raise ValueError("The index format or embedding model changed. Refresh the index before searching.")
            rows = connection.execute(
                "SELECT id, token_count, vector, json_extract(metadata, '$.symbol') AS symbol "
                "FROM chunks ORDER BY id"
            ).fetchall()
            if not rows:
                return RetrievalResult([], None, 0.0, rejected=True)
            vector = _normalized_vector(self.encoder.embed_query(question))
            matrix = np.stack([np.frombuffer(row["vector"], dtype="<f4") for row in rows])
            dense_scores = dict(zip((row["id"] for row in rows), map(float, matrix @ vector), strict=True))
            keyword_scores = _bm25(connection, question, rows)
            dense_order = _candidate_order(dense_scores)
            lexical_order = _candidate_order(keyword_scores)
            max_dense = dense_scores[dense_order[0]]
            max_bm25 = keyword_scores[lexical_order[0]] if lexical_order else 0.0
            if max_dense < min_dense_cosine and max_bm25 < MIN_BM25_SCORE:
                return RetrievalResult([], max_dense, max_bm25, rejected=True)

            fused: dict[int, float] = defaultdict(float)
            for ranking in (dense_order, lexical_order):
                for rank, chunk_id in enumerate(ranking, start=1):
                    fused[chunk_id] += 1 / (RRF_K + rank)
            ordered = sorted(
                fused,
                key=lambda chunk_id: (
                    -fused[chunk_id], -keyword_scores.get(chunk_id, 0.0), -dense_scores[chunk_id], chunk_id,
                ),
            )

            hits = []
            for chunk_id in ordered[:limit]:
                chunk = connection.execute(
                    "SELECT content, metadata FROM chunks WHERE id = ?", (chunk_id,)
                ).fetchone()
                metadata = json.loads(chunk["metadata"])
                metadata.update(
                    dense_score=dense_scores[chunk_id],
                    bm25_score=keyword_scores.get(chunk_id, 0.0),
                    hybrid_score=fused[chunk_id],
                )
                hits.append(Document(page_content=chunk["content"], metadata=metadata))
        return RetrievalResult(hits, max_dense, max_bm25, rejected=False)


def _candidate_order(scores: dict[int, float]) -> list[int]:
    return sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))[:RECALL_K]


def _bm25(
    connection: sqlite3.Connection, question: str, rows: list[sqlite3.Row]
) -> dict[int, float]:
    # Robertson/Sparck Jones IDF with positive scores and standard k1/b defaults.
    lengths = {row["id"]: row["token_count"] for row in rows}
    total_docs = len(lengths)
    average_length = sum(lengths.values()) / total_docs or 1
    symbols = {
        row["id"]: set(tokenize(row["symbol"].rsplit(".", 1)[-1]))
        for row in rows
        if row["symbol"] and not row["symbol"].startswith("<")
    }
    scores: dict[int, float] = defaultdict(float)
    query_tokens = set(tokenize(question))
    for token in sorted(query_tokens):
        postings = connection.execute(
            "SELECT chunk_id, frequency FROM postings WHERE token = ?", (token,)
        ).fetchall()
        matching_docs = len(postings)
        idf = log1p((total_docs - matching_docs + 0.5) / (matching_docs + 0.5))
        for chunk_id, frequency in postings:
            normalizer = 1.2 * (0.25 + 0.75 * lengths[chunk_id] / average_length)
            scores[chunk_id] += idf * (frequency * 2.2) / (frequency + normalizer)
            # Give the declaration more weight than imports and mentions of the same symbol.
            if chunk_id in symbols and token in symbols[chunk_id]:
                scores[chunk_id] += SYMBOL_MATCH_WEIGHT * idf
    # Calibrate the gate across query lengths without changing the lexical ranking.
    query_scale = sqrt(len(query_tokens)) or 1.0
    return {chunk_id: score / query_scale for chunk_id, score in scores.items()}
