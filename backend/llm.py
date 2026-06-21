"""
backend/llm.py
Generates an answer for a query using retrieved chunks as context, via Groq API.
"""

import os
from dotenv import load_dotenv
load_dotenv()
from groq import Groq

# Set GROQ_API_KEY as an environment variable before running:
#   export GROQ_API_KEY="your_key_here"

_client = None


def get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable not set")
        _client = Groq(api_key=api_key)
    return _client


def build_prompt(query: str, hits: list) -> str:
    context_blocks = []
    for i, hit in enumerate(hits):
        chunk = hit["chunk"]
        context_blocks.append(f"[{i+1}] (source: {chunk.source}) {chunk.text}")
    context = "\n\n".join(context_blocks)

    prompt = f"""Answer the question using ONLY the context below. If the context does not contain the answer, say "I cannot find this in the provided documents."

Context:
{context}

Question: {query}

Answer concisely (2-4 sentences), and mention which source number(s) you used."""
    return prompt


def generate_answer(query: str, hits: list, model: str = "llama-3.1-8b-instant") -> dict:
    """
    Generates an answer for one strategy's retrieved hits.
    Returns dict with answer text + latency.
    """
    import time
    t0 = time.time()

    if not hits:
        return {"answer": "No relevant chunks were retrieved to answer this.", "latency_ms": 0}

    client = get_client()
    prompt = build_prompt(query, hits)

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=300,
    )

    answer = response.choices[0].message.content
    return {"answer": answer, "latency_ms": (time.time() - t0) * 1000}


def generate_answers_for_all_strategies(query: str, strategy_results: dict) -> dict:
    """
    strategy_results: dict like {"bm25": result_dict, "dense": result_dict, ...}
    Returns same keys, each mapped to {"answer": ..., "latency_ms": ...}
    """
    answers = {}
    for strategy_name, result in strategy_results.items():
        answers[strategy_name] = generate_answer(query, result["hits"])
    return answers


if __name__ == "__main__":
    # Quick manual test (requires GROQ_API_KEY set + real hits)
    from backend.ingest import build_chunks_from_files
    from backend.retrievers import RAGIndex

    chunks = build_chunks_from_files(["sample.txt"])
    index = RAGIndex(chunks)
    bm25_res = index.search_bm25("refund policy")

    result = generate_answer("What is the refund policy?", bm25_res["hits"])
    print("Answer:", result["answer"])
    print("Latency:", round(result["latency_ms"], 1), "ms")
