"""
backend/pipeline.py
Orchestrates the full flow:
  BM25 (parallel) Dense -> RRF Hybrid -> Reranker
  then generates LLM answers for all 4 strategies in parallel.
Also tracks per-strategy total latency for the UI.
"""

import time
from concurrent.futures import ThreadPoolExecutor

from backend.retrievers import RAGIndex
from backend.llm import generate_answer


def run_full_pipeline(index: RAGIndex, query: str, top_k: int = 5) -> dict:
    """
    Returns a dict like:
    {
        "bm25":     {"hits": [...], "trace": [...], "retrieval_latency_ms": x, "answer": "...", "answer_latency_ms": y, "total_latency_ms": z},
        "dense":    {...},
        "hybrid":   {...},
        "reranked": {...},
    }
    """
    overall_t0 = time.time()

    # --- Step 1: BM25 and Dense run in parallel (independent of each other) ---
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_bm25 = executor.submit(index.search_bm25, query, top_k)
        future_dense = executor.submit(index.search_dense, query, top_k)
        bm25_result = future_bm25.result()
        dense_result = future_dense.result()

    # --- Step 2: Hybrid (RRF) needs both above results -> sequential ---
    hybrid_result = index.search_hybrid(bm25_result, dense_result, top_k=top_k)

    # --- Step 3: Reranker needs hybrid's output -> sequential ---
    reranked_result = index.search_reranked(query, hybrid_result, top_k=top_k)

    retrieval_results = {
        "bm25": bm25_result,
        "dense": dense_result,
        "hybrid": hybrid_result,
        "reranked": reranked_result,
    }

    # --- Step 4: Generate LLM answers for all 4 strategies IN PARALLEL ---
    # (these are independent of each other, so no need to wait sequentially)
    answers = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        future_map = {
            name: executor.submit(generate_answer, query, result["hits"])
            for name, result in retrieval_results.items()
        }
        for name, future in future_map.items():
            answers[name] = future.result()

    # --- Step 5: Combine everything into final per-strategy output ---
    final = {}
    for name, result in retrieval_results.items():
        answer_info = answers[name]
        final[name] = {
            "hits": result["hits"],
            "trace": result["trace"],
            "retrieval_latency_ms": round(result["latency_ms"], 1),
            "answer": answer_info["answer"],
            "answer_latency_ms": round(answer_info["latency_ms"], 1),
            "total_latency_ms": round(result["latency_ms"] + answer_info["latency_ms"], 1),
        }

    final["_overall_latency_ms"] = round((time.time() - overall_t0) * 1000, 1)
    return final


if __name__ == "__main__":
    # Quick manual end-to-end test
    from backend.ingest import build_chunks_from_files

    chunks = build_chunks_from_files(["sample.txt"])
    index = RAGIndex(chunks)

    result = run_full_pipeline(index, "What is the refund policy for international orders?")

    for strategy in ["bm25", "dense", "hybrid", "reranked"]:
        r = result[strategy]
        print(f"\n=== {strategy.upper()} ===")
        print("Trace:", r["trace"])
        print("Retrieval latency:", r["retrieval_latency_ms"], "ms")
        print("Answer latency:", r["answer_latency_ms"], "ms")
        print("Total latency:", r["total_latency_ms"], "ms")
        print("Answer:", r["answer"])

    print("\nOverall pipeline latency:", result["_overall_latency_ms"], "ms")
