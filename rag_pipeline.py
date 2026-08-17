import os
from typing import List, Dict, Tuple

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def extract_pages(pdf_paths: List[str]) -> List[Dict]:
    records = []
    for path in pdf_paths:
        reader = PdfReader(path)
        for page_no, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = " ".join(text.split())
            if text:
                records.append({
                    "file": os.path.basename(path),
                    "page": page_no,
                    "text": text
                })
    return records


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


def build_index(pdf_paths, chunk_size=800, chunk_overlap=120):
    pages = extract_pages(pdf_paths)
    chunks = []

    for page in pages:
        for chunk in chunk_text(page["text"], chunk_size, chunk_overlap):
            chunks.append({
                "file": page["file"],
                "page": page["page"],
                "text": chunk
            })

    if not chunks:
        raise ValueError("No readable text was found in the uploaded PDFs.")

    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index, chunks


def retrieve(question, index, chunks, top_k=4):
    model = SentenceTransformer(EMBEDDING_MODEL)
    query_embedding = model.encode(
        [question],
        normalize_embeddings=True
    ).astype("float32")

    scores, ids = index.search(query_embedding, min(top_k, len(chunks)))
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx >= 0:
            item = dict(chunks[idx])
            item["score"] = float(score)
            results.append(item)
    return results


def _generate_groq(prompt, model_name):
    from groq import Groq
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Set GROQ_API_KEY in your .env file.")
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model_name,
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a document question-answering assistant. "
                    "Answer only from the supplied context. If the answer is "
                    "not supported by the context, say you cannot find it."
                )
            },
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content


def _generate_openai(prompt, model_name):
    from openai import OpenAI
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set OPENAI_API_KEY in your .env file.")
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model_name,
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a document question-answering assistant. "
                    "Answer only from the supplied context. If the answer is "
                    "not supported by the context, say you cannot find it."
                )
            },
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content


def answer_question(question, index, chunks, provider="Groq",
                    model="llama-3.1-8b-instant", top_k=4) -> Tuple[str, List[Dict]]:
    retrieved = retrieve(question, index, chunks, top_k)

    context = "\n\n".join(
        f"[Source: {r['file']}, page {r['page']}]\n{r['text']}"
        for r in retrieved
    )

    prompt = f"""Use the following retrieved document context to answer the question.

CONTEXT:
{context}

QUESTION:
{question}

Give a concise, accurate answer. Mention the source/page when useful.
"""

    if provider == "Groq":
        answer = _generate_groq(prompt, model)
    else:
        answer = _generate_openai(prompt, model)

    return answer, retrieved
