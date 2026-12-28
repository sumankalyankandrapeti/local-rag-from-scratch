import streamlit as st
from rag_engine import LocalHybridRAG

st.set_page_config(page_title="Local Hybrid RAG Lab", page_icon="🔎", layout="wide")
st.title("🔎 Local-First RAG Pipeline from Scratch")
st.caption("Heading Chunking · Titan Embed v2 · ChromaDB · BM25 + RRF · Reranking · Inline Citations")

rag = LocalHybridRAG()

with st.sidebar:
    st.header("Pipeline Controls")
    mode = st.selectbox("Retrieval Mode", ["hybrid_rerank", "hybrid", "dense"])
    model_id = st.selectbox("Answer Model", ["amazon.nova-micro-v1:0", "amazon.nova-lite-v1:0"])
    top_k = st.slider("Top-K Chunks", 2, 6, 4)
    if st.button("Re-index docs/ folder"):
        with st.spinner("Chunking & embedding docs..."):
            count = rag.ingest_folder("docs")
        st.success(f"Indexed {count} chunks!")
    st.caption(f"Chunks currently indexed: {len(rag.docs_cache)}")

query = st.text_input("Ask a question grounded in your docs:")
if st.button("Ask", type="primary") and query:
    with st.spinner(f"Running {mode} retrieval..."):
        result = rag.answer(query, mode=mode, model_id=model_id, top_k=top_k)

    st.subheader("Answer")
    st.markdown(result["answer"])
    u = result["usage"]
    st.caption(f"Tokens — in: {u.get('inputTokens', 0)} · out: {u.get('outputTokens', 0)} · mode: {mode}")

    st.subheader("Retrieved Sources (Inspectable!)")
    for idx, ch in enumerate(result["chunks"], start=1):
        with st.expander(f"[{idx}] {ch['source']} › {ch['section']}"):
            st.write(ch["text"])