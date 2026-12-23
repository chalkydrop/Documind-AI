from dotenv import load_dotenv

load_dotenv()

import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
from pypdf import PdfReader

from rag import RAGEngine

st.set_page_config(page_title="DocuMind AI", page_icon="📚", layout="wide")
st.title("📚 DocuMind AI")
st.caption("Ask questions over your documents using Retrieval-Augmented Generation.")

# Create a separate RAG engine for each user session
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = RAGEngine()

engine = st.session_state.rag_engine

with st.sidebar:
    st.header("1. Add documents")
    uploads = st.file_uploader(
        "Upload PDF, TXT, or Markdown files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if st.button("Index documents", type="primary", disabled=not uploads):
        documents = []
        for upload in uploads:
            suffix = Path(upload.name).suffix.lower()
            raw = upload.getvalue()
            if suffix == ".pdf":
                with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
                    tmp.write(raw)
                    tmp.flush()
                    text = "\n".join(page.extract_text() or "" for page in PdfReader(tmp.name).pages)
            else:
                text = raw.decode("utf-8", errors="ignore")
            if text.strip():
                documents.append({"source": upload.name, "text": text})
        if documents:
            with st.spinner("Creating embeddings and indexing..."):
                count = engine.index_documents(documents)
            st.success(f"Indexed {count} text chunks from {len(documents)} document(s).")
        else:
            st.warning("No readable text was found in the uploaded files.")

    st.divider()
    st.caption("Tip: add a few focused documents for more relevant answers.")

st.header("2. Ask a question")
question = st.text_input("Your question", placeholder="What is the main topic of the documents?")
top_k = st.slider("Retrieved passages", min_value=1, max_value=8, value=4)

if st.button("Get answer", type="primary") or (question and st.session_state.get("submit_question")):
    if not question.strip():
        st.warning("Enter a question first.")
    elif not engine.chunks:
        st.warning("Upload and index documents first.")
    else:
        with st.spinner("Searching documents and generating an answer..."):
            result = engine.answer(question, top_k=top_k)
        st.subheader("Answer")
        st.write(result["answer"])
        st.subheader("Retrieved sources")
        for item in result["sources"]:
            with st.expander(f'{item["source"]} · similarity {item["score"]:.3f}'):
                st.write(item["text"])
