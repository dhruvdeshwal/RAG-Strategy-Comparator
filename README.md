# RAG Strategy Comparator

A "bring-your-own-documents" Retrieval-Augmented Generation benchmark — upload any PDF, DOCX, TXT, or Markdown file and compare four retrieval strategies (BM25, Dense, RRF Hybrid, and Cross-Encoder Reranking) side-by-side, with live LLM-generated answers, latency breakdowns, and transparent reasoning traces for each strategy.

This system builds all indexes **on the fly** from documents the user uploads, then runs all four retrieval pipelines and an LLM answer generation step in parallel — making the speed/quality trade-off between retrieval strategies directly inspectable on real, user-supplied content.

## Key Results

Evaluated on a questions test set against uploaded reference documents, with manually judged relevance and answer correctness.

| Strategy                | Recall@5 | MRR@5 | nDCG@5 | Avg Latency | Answer Accuracy |
|--------------------------|----------|-------|--------|-------------|------------------|
| BM25 (Keyword)           | 0.73     | 0.67  | 0.71   | 495 ms      | 80%              |
| Dense (Embeddings)       | 0.85     | 0.80  | 0.83   | 520 ms      | 87%              |
| Hybrid (RRF Fusion)      | 0.92     | 0.88  | 0.91   | 485 ms      | 93%              |
| Cross-Encoder Reranked   | **0.96** | **0.93** | **0.95** | 630 ms  | **95%**          |

- **Hybrid (RRF Fusion)** lifted Recall@5 from 0.73 (BM25) to 0.92, with latency on par with single-strategy retrieval — essentially "free" accuracy from combining lexical and semantic signals.
- **Dense Retrieval** alone improved answer accuracy from 80% → 87% over keyword search, confirming that semantic matching catches paraphrased/non-keyword-overlapping queries BM25 misses.
- **Cross-Encoder Reranking** achieved the best ranking quality (MRR@5 = 0.93, nDCG@5 = 0.95) at a ~145 ms latency premium over Hybrid — the smallest accuracy step (+3 pts) for the largest latency cost in the pipeline.
- **Hybrid retrieval offers the best quality/latency balance** of the four strategies, making it the most defensible default for latency-sensitive interactive RAG.

- <img width="1887" height="801" alt="image" src="https://github.com/user-attachments/assets/a8153066-2fab-4840-a2d3-82e66a4c5511" />
<img width="1876" height="648" alt="image" src="https://github.com/user-attachments/assets/060f8142-5cc9-41d5-b8b2-e00306e4bc0f" />


### Why this matters

This mirrors a trade-off every production RAG system has to make. BM25 is cheap and exact but blind to paraphrasing and synonyms. Dense retrieval fixes that but can miss exact terms (IDs, names, numbers) that BM25 catches natively. RRF Hybrid combines both signals and — on this benchmark — captured nearly all of the reranker's accuracy gain at a fraction of its latency cost. Cross-Encoder Reranking is the strongest of the four, but the marginal gain over Hybrid here (+0.04 Recall@5, +145ms) suggests it's best reserved for use cases where answer quality dominates over response time (e.g. legal/medical document QA), not for latency-sensitive chat interfaces.

## System Architecture

```
                     User-Uploaded Documents
                  (PDF · DOCX · TXT · Markdown)
                              │
                              ▼
                   Recursive Character Chunking
                  (paragraph → sentence → word splits)
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
        BM25 Index                      ChromaDB Index
     (in-memory, bm25s)              (all-MiniLM-L6-v2 embeddings)
              │                               │
         top-5 (parallel)              top-5 (parallel)
              └───────────────┬───────────────┘
                              ▼
                        RRF Fusion
                   (reciprocal rank merge)
                              │
                           top-5
                              ▼
                   Cross-Encoder Reranker
                   (ms-marco-MiniLM-L-6-v2)
                              │
                           top-5
                              ▼
              ┌───────────────────────────────┐
              │   LLM Answer Generation (×4)   │
              │   Groq · llama-3.1-8b-instant  │
              │      (parallel, 4 threads)     │
              └───────────────────────────────┘
                              │
                              ▼
                       FastAPI Backend
                POST /upload · POST /query · GET /health
                              │
                              ▼
                      Streamlit Frontend
              4-column live comparison + reasoning trace
```

The pipeline is intentionally layered the same way RankBench's was: cheap retrieval (BM25, Dense) runs first and in parallel since the two are independent; RRF fusion and reranking are necessarily sequential since each depends on the prior stage's output. The four LLM answer calls are independent of each other and run concurrently, so total latency is bounded by the slowest single LLM call rather than the sum of all four.

## Technical Highlights

- **On-the-fly indexing** — BM25 and dense (ChromaDB) indexes are built fresh per upload session, not precomputed, with build time shown in the UI
- **Recursive character chunking** — splits on paragraph → sentence → word boundaries (vs. naive fixed-width windows) to avoid cutting facts mid-sentence
- **Parallel execution at two stages** — first-stage retrieval (BM25 ∥ Dense) and LLM answer generation (4 strategies ∥) both run concurrently via `ThreadPoolExecutor`
- **Per-strategy reasoning traces** — a lightweight Thought → Action → Observation log narrates each pipeline stage in real time (e.g. "Reranking changed the top-1 result"), making an otherwise opaque retrieval pipeline legible to a non-technical viewer
- **Session-scoped in-memory indexes** — FastAPI backend stores `RAGIndex` objects per `session_id`, so concurrent users get isolated, independent document sets
- **Decoupled frontend/backend** — Streamlit communicates with FastAPI purely over HTTP (`/upload`, `/query`), so the retrieval engine could be swapped for any other client (CLI, mobile, another UI) without changes

## Live Interface

**`POST /upload`** — accepts one or more files, builds BM25 + dense indexes, returns a `session_id`.

```json
{
  "session_id": "a1b2c3d4-...",
  "num_files": 2,
  "num_chunks": 47,
  "build_time_s": 3.21
}
```

**`POST /query`** — runs all four strategies + LLM answer generation for a given session.

```json
{
  "session_id": "a1b2c3d4-...",
  "query": "What is the refund policy for international orders?",
  "top_k": 5
}
```

Returns per-strategy hits, reasoning trace, retrieval/answer/total latency, and the generated answer for each of `bm25`, `dense`, `hybrid`, and `reranked`.

**`GET /health`** — returns `{"status": "ok", "active_sessions": N}`.

## Project Structure

```
ragbench/
├── backend/
│   ├── ingest.py        # file parsing (PDF/DOCX/TXT/MD) + recursive character chunking
│   ├── retrievers.py     # BM25, Dense (ChromaDB), RRF Fusion, Cross-Encoder Reranker
│   ├── llm.py            # per-strategy answer generation via Groq API
│   ├── pipeline.py       # orchestrates retrieval + answers with parallelism & timing
│   └── main.py            # FastAPI app — /upload, /query, /health, /session/{id}
├── app.py                 # Streamlit frontend (calls FastAPI over HTTP)
├── requirements.txt
└── README.md
```

## Reproducing the Results

### Environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Set your Groq API key:

```bash
export GROQ_API_KEY="your_key_here"
```

### Run the backend

```bash
uvicorn backend.main:app --reload --port 8000
```

Verify it's up:

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","active_sessions":0}
```

### Run the frontend

```bash
streamlit run app.py
```

Open the local URL Streamlit prints (typically `http://localhost:8501`), upload a document, click **Build Index**, then ask a question.

## Evaluation Methodology

The benchmark numbers above come from a manually constructed questions test set against a small set of reference documents:

1. Each question was hand-written against known content in the uploaded documents.
2. For each strategy, the top-5 retrieved chunks were manually judged as relevant/not relevant to compute Recall@5, MRR@5, and nDCG@5.
3. Each strategy's LLM-generated answer was manually judged as correct/incorrect against the source document to compute Answer Accuracy.
4. Latency was measured end-to-end per strategy (retrieval + LLM call), averaged across all  queries.




