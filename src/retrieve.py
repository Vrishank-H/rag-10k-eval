"""Retrieval backends: dense (Chroma + bge-small), sparse (BM25), hybrid
(reciprocal rank fusion of the two), and cross-encoder reranking.
"""
from __future__ import annotations

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb

from src.config import CHROMA_DIR, EMBEDDING_MODEL, RERANKER_MODEL

_embedder = None
_reranker = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


class Index:
    """Holds both a dense (Chroma) and sparse (BM25) index over the same
    chunk set, so dense_search/bm25_search/hybrid_search all operate on
    identical underlying documents.
    """

    def __init__(self, collection_name: str):
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        # Fresh build each run keeps the demo/eval simple — delete any stale
        # collection from a previous run with the same name.
        try:
            self.client.delete_collection(collection_name)
        except Exception:
            pass
        self.collection = self.client.create_collection(collection_name)
        self.chunks = []
        self.bm25 = None

    def build(self, chunks):
        self.chunks = chunks
        embedder = get_embedder()
        vectors = embedder.encode([c.text for c in chunks], show_progress_bar=True).tolist()
        self.collection.add(
            ids=[c.id for c in chunks],
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "section": c.section} for c in chunks],
        )
        tokenized = [c.text.lower().split() for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

    def dense_search(self, query: str, k: int = 10):
        qvec = get_embedder().encode([query]).tolist()
        res = self.collection.query(query_embeddings=qvec, n_results=k)
        return list(zip(res["ids"][0], res["documents"][0]))

    def bm25_search(self, query: str, k: int = 10):
        scores = self.bm25.get_scores(query.lower().split())
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i].id, self.chunks[i].text) for i in ranked]

    def hybrid_search(self, query: str, k: int = 10, rrf_k: int = 60):
        """Reciprocal Rank Fusion: score(doc) = sum(1 / (rrf_k + rank)) across
        retrievers. RRF is used (rather than concatenating raw scores)
        because BM25 and cosine-similarity scores live on incomparable
        scales — RRF only needs each retriever's *ranking*, not its score.
        """
        dense = self.dense_search(query, k=k * 2)
        sparse = self.bm25_search(query, k=k * 2)

        scores: dict[str, float] = {}
        docs: dict[str, str] = {}
        for rank, (doc_id, text) in enumerate(dense):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (rrf_k + rank + 1)
            docs[doc_id] = text
        for rank, (doc_id, text) in enumerate(sparse):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (rrf_k + rank + 1)
            docs[doc_id] = text

        ranked_ids = sorted(scores, key=scores.get, reverse=True)[:k]
        return [(doc_id, docs[doc_id]) for doc_id in ranked_ids]

    def rerank(self, query: str, candidates: list[tuple[str, str]], k: int = 5):
        reranker = get_reranker()
        pairs = [[query, text] for _, text in candidates]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:k]
        return [c for c, _ in ranked]
