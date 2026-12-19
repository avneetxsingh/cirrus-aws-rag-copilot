"""Retrieval layer for Cirrus: vector search over ChromaDB with similarity filtering and MMR.

Shared by the notebook, the evaluation script and the Streamlit app, so every
entry point retrieves exactly the same way.
"""

from functools import lru_cache
from pathlib import Path

import chromadb
import numpy as np
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

PROJECT_DIR = Path(__file__).resolve().parent
VECTOR_DIR = PROJECT_DIR / "chroma_db"
COLLECTION_NAME = "cirrus_knowledge_base"

# The collection was built with this model; queries must use the same one
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embeddings():
    """Load the local embedding model once per process."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


@lru_cache(maxsize=1)
def load_vector_collection():
    """Connect to the persisted ChromaDB collection."""
    client = chromadb.PersistentClient(path=str(VECTOR_DIR))
    return client.get_collection(name=COLLECTION_NAME, embedding_function=None)


def retrieve_candidates(query, k=5, where=None):
    """Return the top-k chunks for a query, ranked by cosine similarity."""
    query_vector = np.asarray(get_embeddings().embed_query(query), dtype=np.float32)

    results = load_vector_collection().query(
        query_embeddings=[query_vector.tolist()],
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances", "embeddings"]
    )

    if not results["ids"][0]:
        return []

    document_vectors = np.asarray(results["embeddings"][0], dtype=np.float32)

    # Stored and query vectors are normalized, so the dot product is cosine similarity
    similarity_scores = document_vectors @ query_vector

    candidates = [
        {
            "chunk_id": chunk_id,
            "content": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
            "similarity": float(similarity_scores[i]),
            "embedding": document_vectors[i]
        }
        for i, chunk_id in enumerate(results["ids"][0])
    ]

    return sorted(candidates, key=lambda x: x["similarity"], reverse=True)


def filter_by_similarity(results, threshold=0.40):
    """Keep only candidates at or above the similarity threshold."""
    return [result for result in results if result["similarity"] >= threshold]


def mmr_rerank(candidates, k=5, lambda_mult=0.7):
    """Select relevant, diverse chunks using maximal marginal relevance."""
    if not 0 <= lambda_mult <= 1:
        raise ValueError("lambda_mult must be between 0 and 1.")
    if not candidates or k <= 0:
        return []

    relevance = np.asarray([item["similarity"] for item in candidates])
    vectors = np.asarray([item["embedding"] for item in candidates], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)

    first = int(np.argmax(relevance))
    selected = [first]
    available = np.ones(len(candidates), dtype=bool)
    available[first] = False
    redundancy = vectors @ vectors[first]

    while len(selected) < min(k, len(candidates)):
        scores = lambda_mult * relevance - (1 - lambda_mult) * redundancy
        index = int(np.argmax(np.where(available, scores, -np.inf)))
        selected.append(index)
        available[index] = False
        redundancy = np.maximum(redundancy, vectors @ vectors[index])

    return [candidates[index] for index in selected]


def retrieve(query, k=5, fetch_k=20, search_type="mmr", threshold=None, where=None, lambda_mult=0.7):
    """Run the full retrieval pipeline and return a trace of every stage.

    The trace (candidates -> filtered -> selected) powers the app's
    "how Cirrus found this" panel and the evaluation script.
    """
    if search_type not in ["similarity", "mmr"]:
        raise ValueError("Unsupported search type.")

    # MMR needs a larger pool to pick diverse results from
    candidate_count = max(fetch_k, k) if search_type == "mmr" else k

    candidates = retrieve_candidates(query=query, k=candidate_count, where=where)
    filtered = candidates if threshold is None else filter_by_similarity(candidates, threshold)

    if search_type == "mmr":
        selected = mmr_rerank(candidates=filtered, k=k, lambda_mult=lambda_mult)
    else:
        selected = filtered[:k]

    return {"candidates": candidates, "filtered": filtered, "selected": selected}


def retrieve_documents(query, k=5, fetch_k=20, search_type="mmr", threshold=None, where=None, lambda_mult=0.7):
    """Retrieve chunks and return them as LangChain Documents."""
    trace = retrieve(query, k, fetch_k, search_type, threshold, where, lambda_mult)

    return [
        Document(
            page_content=result["content"],
            metadata={**result["metadata"], "similarity_score": result["similarity"]}
        )
        for result in trace["selected"]
    ]
