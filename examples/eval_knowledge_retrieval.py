"""Compare the old FastEmbed path and the hybrid index on the original 25 questions."""

import argparse
import json
from os import environ
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from retrieval_graph.local_retrieval import FastEmbedEncoder

EXAMPLES_DIR = Path(__file__).resolve().parent
MODEL_NAME = "BAAI/bge-small-zh-v1.5"
MIN_SCORE = 0.565
HIT_SCORES = ("dense_score", "bm25_score", "hybrid_score")


def measure(rows, key, limit):
    """Count hits for related questions and correct rejections for unrelated questions."""
    positive = [row for row in rows if row["expected_note"] is not None]
    negative = [row for row in rows if row["expected_note"] is None]
    hits = sum(
        any(
            hit["source_type"] == "note" and hit["source"] == row["expected_note"]
            for hit in row[key]["hits"][:limit]
        )
        for row in positive
    )
    rejections = sum(not row[key]["hits"] for row in negative)
    return {
        "related_hits": hits,
        "related_total": len(positive),
        "unrelated_rejected": rejections,
        "unrelated_total": len(negative),
        "correct_total": hits + rejections,
        "questions": len(rows),
    }


def summarize(rows, key, limit):
    """Report aggregate and original split counts at the given rank cutoff."""
    return {
        "top_k": limit,
        "all": measure(rows, key, limit),
        **{
            split: measure([row for row in rows if row["split"] == split], key, limit)
            for split in ("calibration", "holdout")
        },
    }


def describe_hits(docs, score):
    """Keep the source labels and citations needed to audit each answer."""
    return {
        "max_cosine": float(score) if score is not None else None,
        "hits": [
            {
                "source_type": doc.metadata["source_type"],
                "source": doc.metadata["source"],
                "citation": doc.metadata.get("citation"),
                **{key: doc.metadata[key] for key in HIT_SCORES if key in doc.metadata},
            }
            for doc in docs
        ],
    }


def main() -> None:
    """Replay the benchmark locally with the cached FastEmbed model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--store-dir", type=Path, default=EXAMPLES_DIR.parent / ".rag_store")
    parser.add_argument("--details", action="store_true", help="include citations and scores per question")
    args = parser.parse_args()

    if not args.baseline_only and not (args.store_dir / "index.sqlite3").is_file():
        parser.error(f"Build the local index before evaluating it: {args.store_dir}")
    environ.setdefault("HF_HUB_OFFLINE", "1")
    cases = json.loads((EXAMPLES_DIR / "knowledge_retrieval_eval.json").read_text(encoding="utf-8"))
    encoder = FastEmbedEncoder(MODEL_NAME)
    baseline = InMemoryVectorStore(encoder)
    baseline.add_documents([
        Document(
            page_content=path.read_text(encoding="utf-8"),
            metadata={"source": path.name, "source_type": "note"},
        )
        for path in sorted((EXAMPLES_DIR / "notes").glob("*.md"))
    ])
    for case in cases:
        hits = baseline.similarity_search_with_score(case["question"], k=3)
        accepted = [doc for doc, score in hits if score >= MIN_SCORE]
        case["baseline"] = describe_hits(accepted, hits[0][1] if hits else None)

    result = {
        "minimum_cosine": MIN_SCORE,
        "baseline": summarize(cases, "baseline", 3),
    }
    if not args.baseline_only:
        from retrieval_graph.hybrid_retrieval import (
            MIN_BM25_SCORE,
            MIN_DENSE_COSINE,
            HybridKnowledgeStore,
        )

        hybrid = HybridKnowledgeStore(args.store_dir, encoder)
        for case in cases:
            retrieved = hybrid.retrieve(case["question"], limit=5)
            case["hybrid"] = {
                **describe_hits(retrieved.hits, retrieved.max_dense_cosine),
                "max_bm25_score": retrieved.max_bm25_score,
                "rejected": retrieved.rejected,
            }
        result.update(
            hybrid_gate={
                "minimum_dense_cosine": MIN_DENSE_COSINE,
                "minimum_bm25_score": MIN_BM25_SCORE,
                "bm25_score_scale": "BM25 with symbol weighting / sqrt(distinct query tokens)",
                "reject_when": "max_cosine < minimum_dense_cosine AND max_bm25_score < minimum_bm25_score",
            },
            hybrid_top3=summarize(cases, "hybrid", 3),
            hybrid_top5=summarize(cases, "hybrid", 5),
        )

    if args.details:
        result["cases"] = cases
    print(json.dumps(result, ensure_ascii=False, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
