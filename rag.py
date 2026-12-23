from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv(Path(__file__).resolve().parent / ".env")

"""A compact RAG pipeline: chunk -> embed -> retrieve -> generate."""
import os
import re
from dataclasses import dataclass
from typing import List, Dict

import numpy as np


@dataclass
class Chunk:
    source: str
    text: str
    embedding: np.ndarray


def split_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """Split text into overlapping character windows, preferring word boundaries."""
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


class RAGEngine:
    def __init__(self, client=None, embedding_model="text-embedding-3-small",
                 chat_model="gpt-4o-mini"):
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.client = client
        self.embedding_model = embedding_model
        self.chat_model = chat_model
        self.chunks: List[Chunk] = []

    def _embed(self, texts: List[str]) -> np.ndarray:
        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=texts,
        )
        vectors = [item.embedding for item in response.data]
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-12)

    def index_documents(self, documents: List[Dict[str, str]]) -> int:
        """Replace the in-memory index with chunks from the supplied documents."""
        pending = []
        for document in documents:
            for text in split_text(document["text"]):
                pending.append((document["source"], text))
        if not pending:
            self.chunks = []
            return 0

        vectors = self._embed([text for _, text in pending])
        self.chunks = [
            Chunk(source=source, text=text, embedding=vector)
            for (source, text), vector in zip(pending, vectors)
        ]
        return len(self.chunks)

    def retrieve(self, question: str, top_k: int = 4) -> List[Dict]:
        if not self.chunks:
            return []
        query_vector = self._embed([question])[0]
        scores = np.asarray([chunk.embedding @ query_vector for chunk in self.chunks])
        indices = np.argsort(scores)[::-1][:top_k]
        return [
            {
                "source": self.chunks[i].source,
                "text": self.chunks[i].text,
                "score": float(scores[i]),
            }
            for i in indices
        ]

    def answer(self, question: str, top_k: int = 4) -> Dict:
        sources = self.retrieve(question, top_k=top_k)
        if not sources:
            return {"answer": "I don't have any indexed documents to answer from.", "sources": []}

        context = "\n\n".join(
            f"[Source: {item['source']}]\n{item['text']}" for item in sources
        )
        response = self.client.chat.completions.create(
            model=self.chat_model,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer the user's question using only the supplied context. "
                        "If the context does not contain the answer, say you do not know. "
                        "Do not invent facts. Mention source filenames when useful."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
        )
        return {"answer": response.choices[0].message.content or "", "sources": sources}
from types import SimpleNamespace

import numpy as np

from rag import Chunk, RAGEngine


class FakeEmbeddings:
    def create(self, model, input):
        return SimpleNamespace(
            data=[
                SimpleNamespace(embedding=[1.0, 0.0])
                for _ in input
            ]
        )


class FakeClient:
    def __init__(self):
        self.embeddings = FakeEmbeddings()


def test_retrieve_returns_most_relevant_chunks():
    engine = RAGEngine(client=FakeClient())

    engine.chunks = [
        Chunk(
            source="document1.txt",
            text="Python is a programming language.",
            embedding=np.array([1.0, 0.0], dtype=np.float32)
        ),
        Chunk(
            source="document2.txt",
            text="The weather is sunny today.",
            embedding=np.array([0.0, 1.0], dtype=np.float32)
        ),
        Chunk(
            source="document3.txt",
            text="Python supports machine learning.",
            embedding=np.array([0.9, 0.1], dtype=np.float32)
        )
    ]

    results = engine.retrieve("What is Python?", top_k=2)

    assert len(results) == 2
    assert results[0]["source"] == "document1.txt"
    assert results[1]["source"] == "document3.txt"
    assert results[0]["score"] > results[1]["score"]
