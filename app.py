import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import build_index, answer_question

load_dotenv()

st.set_page_config(page_title="PDF RAG Assistant", page_icon="📚", layout="wide")
st.title("📚 AI PDF Research Assistant")
st.caption("Retrieval-Augmented Generation (RAG) chatbot for your documents")

with st.sidebar:
    st.header("Settings")
    provider = st.selectbox("LLM Provider", ["Groq", "OpenAI"])
    model = st.text_input(
        "Model",
        value="llama-3.1-8b-instant" if provider == "Groq" else "gpt-4o-mini"
    )
    chunk_size = st.slider("Chunk size", 300, 1500, 800, 100)
    chunk_overlap = st.slider("Chunk overlap", 50, 300, 120, 10)
    top_k = st.slider("Retrieved chunks", 2, 8, 4)

uploaded = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded:
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for f in uploaded:
            path = os.path.join(tmp, f.name)
            with open(path, "wb") as out:
                out.write(f.getbuffer())
            paths.append(path)

        if st.button("Build Knowledge Base", type="primary"):
            with st.spinner("Extracting, chunking and indexing documents..."):
                index, chunks = build_index(
                    paths,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap
                )
                st.session_state["index"] = index
                st.session_state["chunks"] = chunks
                st.success(f"Indexed {len(chunks)} document chunks.")

if "index" in st.session_state:
    question = st.chat_input("Ask a question about your uploaded documents...")
    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving context and generating answer..."):
                try:
                    answer, sources = answer_question(
                        question,
                        st.session_state["index"],
                        st.session_state["chunks"],
                        provider=provider,
                        model=model,
                        top_k=top_k
                    )
                    st.write(answer)
                    if sources:
                        with st.expander("Sources"):
                            for s in sources:
                                st.markdown(
                                    f"**{s['file']} — page {s['page']}**\n\n"
                                    f"{s['text'][:700]}..."
                                )
                except Exception as e:
                    st.error(str(e))
else:
    st.info("Upload one or more PDFs and click **Build Knowledge Base** to begin.")
