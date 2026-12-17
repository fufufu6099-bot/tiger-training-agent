from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

from retrieval_graph.hybrid_retrieval import (
    MIN_BM25_SCORE,
    HybridKnowledgeStore,
    tokenize,
)
from retrieval_graph.knowledge_sources import SourceFile


class StubEncoder(Embeddings):
    def __init__(self):
        self.embedded = []

    def embed_documents(self, texts):
        self.embedded.extend(texts)
        if any("fail embedding" in text for text in texts):
            raise RuntimeError("test embedding failure")
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [0.0, 1.0] if text in {"unrelated", "Sinkhorn"} else [1.0, 0.0]


def write_note(directory: Path, name: str, text: str) -> SourceFile:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return SourceFile(path, "note", name)


def test_persisted_hybrid_ranks_exact_terms_and_rejects_without_evidence(tmp_path):
    notes = [
        write_note(tmp_path, "generic.md", "# Generic\nOther retrieval content."),
        write_note(tmp_path, "metrics.md", "# Metrics\nNDCG@20 RQ-VAE Sinkhorn AdamW 碰撞率"),
    ]
    assert set(tokenize("NDCG@20 RQ-VAE Sinkhorn AdamW 碰撞率 sinkhorn_algorithm getNDCGScore")) == {
        "ndcg@20", "ndcg", "rq-vae", "sinkhorn", "adamw", "adam", "w", "碰撞", "撞率",
        "sinkhorn_algorithm", "algorithm", "getndcgscore", "get", "score",
    }
    directory = tmp_path / "index"
    HybridKnowledgeStore(directory, StubEncoder()).sync(notes)
    reopened = HybridKnowledgeStore(directory, StubEncoder())
    hits, cosine = reopened.search("NDCG@20 RQ-VAE")
    assert cosine == 1.0
    assert hits[0].metadata["citation"] == "[note: metrics.md > Metrics]"
    assert hits[0].metadata["bm25_score"] > hits[1].metadata["bm25_score"]
    assert reopened.search("unrelated") == ([], 0.0)
    assert not reopened.encoder.embedded


def test_strong_bm25_can_admit_a_hit_outside_the_dense_top_15(tmp_path):
    notes = [
        write_note(tmp_path, f"generic{index}.md", "# Generic\nOther retrieval content.")
        for index in range(16)
    ]
    notes.append(write_note(tmp_path, "metrics.md", "# Algorithm\nsinkhorn_algorithm"))
    store = HybridKnowledgeStore(tmp_path / "index", StubEncoder())
    store.sync(notes)

    result = store.retrieve("Sinkhorn", limit=3)
    assert result.max_dense_cosine == 0.0
    assert result.max_bm25_score >= MIN_BM25_SCORE
    assert not result.rejected
    assert any(hit.metadata["citation"] == "[note: metrics.md > Algorithm]" for hit in result.hits)


def test_sync_reuses_md5_and_replaces_or_removes_chunks_atomically(tmp_path):
    encoder = StubEncoder()
    store = HybridKnowledgeStore(tmp_path / "index", encoder)
    keep = write_note(tmp_path, "keep.md", "# Keep\nKeep this.")
    change = write_note(tmp_path, "change.md", "# Old\nBefore editing.")
    assert store.sync([keep, change]).updated_files == 2
    assert store.sync([keep, change]).unchanged_files == 2
    assert len(encoder.embedded) == 2

    write_note(tmp_path, "change.md", "# Broken\nfail embedding")
    with pytest.raises(RuntimeError, match="test embedding failure"):
        store.sync([change])
    hits, _ = store.search("Before editing")
    assert {hit.metadata["section"] for hit in hits} == {"Keep", "Old"}

    write_note(tmp_path, "change.md", "# New\nAfter editing.")
    report = store.sync([change])
    assert (report.updated_files, report.unchanged_files, report.removed_files) == (1, 0, 1)
    assert report.chunks_by_source["note"] == 1
    hits, _ = store.search("After editing")
    assert [hit.metadata["section"] for hit in hits] == ["New"]
