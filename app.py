"""
app.py
Streamlit frontend — talks to the FastAPI backend (backend/main.py) over HTTP.
Run the backend first: uvicorn backend.main:app --reload --port 8000
Then run this: streamlit run app.py
"""

import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Strategy Comparator", layout="wide")

STRATEGY_LABELS = {
    "bm25": "BM25 (Keyword)",
    "dense": "Dense (Embeddings)",
    "hybrid": "Hybrid (RRF Fusion)",
    "reranked": "Reranked (Cross-Encoder)",
}

# ---------- Session state init ----------
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "doc_stats" not in st.session_state:
    st.session_state.doc_stats = None


# ---------- Sidebar: upload + build index ----------
st.sidebar.header("📂 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF, DOCX, TXT, or MD files",
    type=["pdf", "docx", "txt", "md"],
    accept_multiple_files=True,
)

if st.sidebar.button("Build Index", type="primary", disabled=not uploaded_files):
    with st.spinner("Uploading and building index..."):
        files_payload = [
            ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
            for f in uploaded_files
        ]
        try:
            resp = requests.post(f"{API_URL}/upload", files=files_payload, timeout=300)
            resp.raise_for_status()
            data = resp.json()
            st.session_state.session_id = data["session_id"]
            st.session_state.doc_stats = data
            st.sidebar.success("Index built successfully!")
        except requests.exceptions.ConnectionError:
            st.sidebar.error("Cannot reach backend. Is the FastAPI server running on port 8000?")
        except requests.exceptions.HTTPError as e:
            st.sidebar.error(f"Backend error: {e.response.json().get('detail', str(e))}")

if st.session_state.doc_stats:
    stats = st.session_state.doc_stats
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Index Info**")
    st.sidebar.write(f"📄 Files: {stats['num_files']}")
    st.sidebar.write(f"🧩 Chunks: {stats['num_chunks']}")
    st.sidebar.write(f"⏱️ Build time: {stats['build_time_s']}s")


# ---------- Main area ----------
st.title("🔍 RAG Strategy Comparator")
st.caption("Upload your own documents and compare BM25, Dense, Hybrid, and Reranked retrieval — side by side.")

if st.session_state.session_id is None:
    st.info("👈 Upload documents and click **Build Index** to get started.")
    st.stop()

query = st.text_input("Ask a question about your documents:", placeholder="e.g. What is the refund policy?")
search_clicked = st.button("Search", type="primary", disabled=not query)

if search_clicked and query:
    with st.spinner("Running all 4 retrieval strategies..."):
        try:
            resp = requests.post(
                f"{API_URL}/query",
                json={"session_id": st.session_state.session_id, "query": query, "top_k": 5},
                timeout=120,
            )
            resp.raise_for_status()
            results = resp.json()
        except requests.exceptions.ConnectionError:
            st.error("Cannot reach backend. Is the FastAPI server running on port 8000?")
            st.stop()
        except requests.exceptions.HTTPError as e:
            st.error(f"Backend error: {e.response.json().get('detail', str(e))}")
            st.stop()

    overall_latency = results.pop("_overall_latency_ms")
    st.markdown(f"**Overall pipeline latency:** `{overall_latency} ms`")

    cols = st.columns(4)
    strategy_order = ["bm25", "dense", "hybrid", "reranked"]

    for col, strategy in zip(cols, strategy_order):
        r = results[strategy]
        with col:
            st.subheader(STRATEGY_LABELS[strategy])
            st.caption(
                f"⚡ {r['total_latency_ms']}ms total "
                f"(retrieval: {r['retrieval_latency_ms']}ms, LLM: {r['answer_latency_ms']}ms)"
            )

            st.markdown("**Answer:**")
            st.write(r["answer"])

            with st.expander("🧠 Show reasoning trace"):
                for line in r["trace"]:
                    st.text(line)

            with st.expander(f"📑 Retrieved chunks ({len(r['hits'])})"):
                for i, hit in enumerate(r["hits"]):
                    page_info = f" | page {hit['page']}" if hit["page"] else ""
                    st.markdown(f"**[{i+1}] {hit['source']}{page_info}** — score: `{hit['score']:.3f}`")
                    text = hit["text"]
                    st.text(text[:300] + ("..." if len(text) > 300 else ""))
                    st.markdown("---")
