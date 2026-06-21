"""
backend/retrievers.py
BM25, Dense (ChromaDB + sentence-transformers), RRF fusion, and Cross-Encoder reranking.
"""

import time
import uuid
from typing import List, Dict

import bm25s
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

from backend.ingest import Chunk

# ---------- Models (load once, reused across queries) ----------

_embed_model = None
_reranker_model = None


def get_embed_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")  # small, CPU-friendly
    return _embed_model


def get_reranker_model():
    global _reranker_model
    if _reranker_model is None:
        _reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker_model


# ---------- Index container ----------

class RAGIndex:
    """Holds BM25 index + Chroma collection + chunk lookup for one session."""

    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.id_to_chunk = {str(c.chunk_id): c for c in chunks}

        # --- BM25 index ---
        corpus_texts = [c.text for c in chunks]
        corpus_tokens = bm25s.tokenize(corpus_texts, stopwords="en")
        self.bm25 = bm25s.BM25()
        self.bm25.index(corpus_tokens)

        # --- Chroma (dense) index ---
        client = chromadb.EphemeralClient()  # in-memory, fresh per session
        collection_name = f"rag_{uuid.uuid4().hex[:8]}"
        self.collection = client.create_collection(collection_name)

        embed_model = get_embed_model()
        embeddings = embed_model.encode(corpus_texts, show_progress_bar=False).tolist()
        self.collection.add(
            ids=[str(c.chunk_id) for c in chunks],
            embeddings=embeddings,
            documents=corpus_texts,
            metadatas=[{"source": c.source, "page": c.page or 0} for c in chunks],
        )

    # ---------- Strategy 1: BM25 ----------
    def search_bm25(self, query: str, top_k: int = 5) -> Dict:
        t0 = time.time()
        query_tokens = bm25s.tokenize([query], stopwords="en")
        results, scores = self.bm25.retrieve(query_tokens, k=top_k, corpus=None)
        idx_list = results[0]
        score_list = scores[0]

        hits = []
        for idx, score in zip(idx_list, score_list):
            chunk = self.chunks[idx]
            hits.append({"chunk": chunk, "score": float(score)})

        return {
            "strategy": "bm25",
            "hits": hits,
            "latency_ms": (time.time() - t0) * 1000,
            "trace": [
                f"Thought: Find passages matching keywords in '{query}'",
                f"Action: Run BM25 search over {len(self.chunks)} chunks",
                f"Observation: Found {len(hits)} candidates, top score {hits[0]['score']:.2f}" if hits else "Observation: No candidates found",
            ],
        }

    # ---------- Strategy 2: Dense (Chroma) ----------
    def search_dense(self, query: str, top_k: int = 5) -> Dict:
        t0 = time.time()
        embed_model = get_embed_model()
        query_emb = embed_model.encode([query]).tolist()

        results = self.collection.query(query_embeddings=query_emb, n_results=top_k)

        hits = []
        for chunk_id, distance in zip(results["ids"][0], results["distances"][0]):
            chunk = self.id_to_chunk[chunk_id]
            similarity = 1 - distance  # chroma returns distance; convert to similarity-ish score
            hits.append({"chunk": chunk, "score": float(similarity)})

        return {
            "strategy": "dense",
            "hits": hits,
            "latency_ms": (time.time() - t0) * 1000,
            "trace": [
                f"Thought: Find passages semantically similar to '{query}'",
                "Action: Embed query and search Chroma vector index",
                f"Observation: Found {len(hits)} candidates, top score {hits[0]['score']:.3f}" if hits else "Observation: No candidates found",
            ],
        }

    # ---------- Strategy 3: RRF Hybrid ----------
    def search_hybrid(self, bm25_result: Dict, dense_result: Dict, top_k: int = 5, k_rrf: int = 60) -> Dict:
        t0 = time.time()

        rrf_scores = {}
        chunk_lookup = {}

        for rank, hit in enumerate(bm25_result["hits"]):
            cid = hit["chunk"].chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0) + 1 / (k_rrf + rank + 1)
            chunk_lookup[cid] = hit["chunk"]

        for rank, hit in enumerate(dense_result["hits"]):
            cid = hit["chunk"].chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0) + 1 / (k_rrf + rank + 1)
            chunk_lookup[cid] = hit["chunk"]

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        hits = [{"chunk": chunk_lookup[cid], "score": score} for cid, score in ranked]

        return {
            "strategy": "hybrid",
            "hits": hits,
            "latency_ms": (time.time() - t0) * 1000,
            "trace": [
                "Thought: Combine keyword and semantic rankings to balance both signals",
                "Action: Apply Reciprocal Rank Fusion (RRF) over BM25 + Dense results",
                f"Observation: Merged into {len(hits)} ranked candidates",
            ],
        }

    # ---------- Strategy 4: Reranker ----------
    def search_reranked(self, query: str, hybrid_result: Dict, top_k: int = 5) -> Dict:
        t0 = time.time()
        reranker = get_reranker_model()

        candidates = hybrid_result["hits"]
        pairs = [[query, hit["chunk"].text] for hit in candidates]
        scores = reranker.predict(pairs) if pairs else []

        rescored = sorted(
            zip(candidates, scores), key=lambda x: x[1], reverse=True
        )[:top_k]

        old_order = [hit["chunk"].chunk_id for hit in candidates]
        hits = [{"chunk": hit["chunk"], "score": float(score)} for hit, score in rescored]
        new_order = [hit["chunk"].chunk_id for hit in hits]

        moved_note = "Order unchanged" if old_order[:top_k] == new_order else "Ranking changed after reranking"

        return {
            "strategy": "reranked",
            "hits": hits,
            "latency_ms": (time.time() - t0) * 1000,
            "trace": [
                "Thought: Re-score top candidates with a model that reads query+passage together",
                f"Action: Run cross-encoder on {len(candidates)} hybrid candidates",
                f"Observation: {moved_note}",
            ],
        }
