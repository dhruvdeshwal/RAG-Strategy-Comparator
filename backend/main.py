"""
backend/main.py
FastAPI backend exposing upload/query endpoints.
Streamlit (app.py) talks to this over HTTP instead of importing backend code directly.
"""

import os
import shutil
import tempfile
import time
import uuid

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from backend.ingest import build_chunks_from_files
from backend.retrievers import RAGIndex
from backend.pipeline import run_full_pipeline

app = FastAPI(title="RAGBench API")

# In-memory session store: session_id -> RAGIndex
SESSIONS = {}


class QueryRequest(BaseModel):
    session_id: str
    query: str
    top_k: int = 5


@app.get("/health")
def health():
    return {"status": "ok", "active_sessions": len(SESSIONS)}


@app.post("/upload")
def upload_files(files: list[UploadFile] = File(...)):
    t0 = time.time()
    tmp_dir = tempfile.mkdtemp()
    file_paths = []

    try:
        for f in files:
            path = os.path.join(tmp_dir, f.filename)
            with open(path, "wb") as out:
                shutil.copyfileobj(f.file, out)
            file_paths.append(path)

        chunks = build_chunks_from_files(file_paths)
        if not chunks:
            raise HTTPException(status_code=400, detail="No text could be extracted from the uploaded files.")

        index = RAGIndex(chunks)
        session_id = str(uuid.uuid4())
        SESSIONS[session_id] = index

        return {
            "session_id": session_id,
            "num_files": len(file_paths),
            "num_chunks": len(chunks),
            "build_time_s": round(time.time() - t0, 2),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _serialize_results(results: dict) -> dict:
    """Convert Chunk dataclass objects inside hits into plain JSON-safe dicts."""
    overall_latency = results.get("_overall_latency_ms")
    serialized = {}
    for strategy, r in results.items():
        if strategy == "_overall_latency_ms":
            continue
        hits_out = []
        for hit in r["hits"]:
            chunk = hit["chunk"]
            hits_out.append({
                "text": chunk.text,
                "source": chunk.source,
                "page": chunk.page,
                "chunk_id": chunk.chunk_id,
                "score": hit["score"],
            })
        serialized[strategy] = {
            "hits": hits_out,
            "trace": r["trace"],
            "retrieval_latency_ms": r["retrieval_latency_ms"],
            "answer": r["answer"],
            "answer_latency_ms": r["answer_latency_ms"],
            "total_latency_ms": r["total_latency_ms"],
        }
    serialized["_overall_latency_ms"] = overall_latency
    return serialized


@app.post("/query")
def query(req: QueryRequest):
    index = SESSIONS.get(req.session_id)
    if index is None:
        raise HTTPException(status_code=404, detail="Session not found. Please upload documents again.")

    results = run_full_pipeline(index, req.query, top_k=req.top_k)
    return _serialize_results(results)


@app.delete("/session/{session_id}")
def delete_session(session_id: str):
    SESSIONS.pop(session_id, None)
    return {"deleted": session_id}
