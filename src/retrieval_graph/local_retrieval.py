"""Run the template's retriever locally with FastEmbed and an in-memory index."""

from functools import cache
from pathlib import Path

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore, VectorStoreRetriever

from retrieval_graph.configuration import IndexConfiguration


class FastEmbedEncoder(Embeddings):
    """Adapt FastEmbed to the embedding interface used by the vector store."""

    def __init__(self, model_name: str) -> None:
        """Load the encoder with a project-local model cache."""
        self.model = TextEmbedding(
            model_name=model_name,
            cache_dir=str(Path(".cache") / "fastembed"),
            threads=2,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Encode the saved document passages."""
        return [vector.tolist() for vector in self.model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        """Encode a user's search query."""
        vector = next(iter(self.model.query_embed(text)))
        return [float(value) for value in vector]


@cache
def memory_store(model_name: str) -> InMemoryVectorStore:
    """Share one index between indexing and retrieval in the current process."""
    return InMemoryVectorStore(FastEmbedEncoder(model_name))


def make_memory_retriever(configuration: IndexConfiguration) -> VectorStoreRetriever:
    """Build a retriever that only searches documents belonging to this user."""
    prefix, _, model_name = configuration.embedding_model.partition("/")
    if prefix != "fastembed" or not model_name:
        raise ValueError("The memory retriever expects fastembed/<model-name>.")

    store = memory_store(model_name)
    return store.as_retriever(
        search_kwargs={
            **configuration.search_kwargs,
            "filter": lambda doc: doc.metadata.get("user_id") == configuration.user_id,
        }
    )
