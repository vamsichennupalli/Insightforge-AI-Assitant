"""
knowledge_base.py
-----------------
Builds a FAISS vector store from the sales data knowledge chunks.
Uses OllamaEmbeddings when Ollama is running locally; falls back to
TF-IDF embeddings so the code works offline/in testing environments.
"""

import pickle
import faiss
import numpy as np
import requests
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from typing import List

from data_loader import load_sales_data, compute_summary_statistics, build_knowledge_chunks

INDEX_PATH = "faiss_index.pkl"


def _ollama_available() -> bool:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def _ollama_embed(texts: list, model: str = "nomic-embed-text") -> np.ndarray:
    """Embed a list of texts using Ollama's embedding endpoint."""
    embeddings = []
    for text in texts:
        r = requests.post(
            "http://localhost:11434/api/embeddings",
            json={"model": model, "prompt": text},
            timeout=30,
        )
        embeddings.append(r.json()["embedding"])
    return np.array(embeddings, dtype="float32")


class TfidfEmbedder:
    """
    Offline TF-IDF embedder — no downloads required.
    Used automatically when Ollama is not running.
    """
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.vectorizer = TfidfVectorizer(
            max_features=dim, ngram_range=(1, 2), sublinear_tf=True
        )
        self._fitted = False

    def fit(self, corpus: list):
        self.vectorizer.fit(corpus)
        self._fitted = True
        return self

    def encode(self, texts: list) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() with the corpus first.")
        X = self.vectorizer.transform(texts).toarray().astype("float32")
        # Pad or trim to self.dim
        if X.shape[1] < self.dim:
            X = np.pad(X, ((0, 0), (0, self.dim - X.shape[1])))
        return X[:, : self.dim]


class SalesKnowledgeBase:
    def __init__(self, chunks: list, ollama_model: str = "nomic-embed-text"):
        self.chunks = chunks
        self.ollama_model = ollama_model
        self.use_ollama = _ollama_available()
        self.tfidf = None
        self.index = None
        self.documents = []
        self.dim = None

        if self.use_ollama:
            print(f"Ollama detected — using '{ollama_model}' for embeddings.")
        else:
            print("Ollama not detected — using TF-IDF embedder (offline mode).")

    def build(self):
        """Embed all chunks and build the FAISS index."""
        print("Building FAISS index...")

        if self.use_ollama:
            embeddings = _ollama_embed(self.chunks, self.ollama_model)
        else:
            self.tfidf = TfidfEmbedder(dim=512)
            self.tfidf.fit(self.chunks)
            embeddings = self.tfidf.encode(self.chunks)

        embeddings = normalize(embeddings, norm="l2")
        self.dim = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(embeddings)

        self.documents = [
            Document(page_content=chunk, metadata={"chunk_id": i})
            for i, chunk in enumerate(self.chunks)
        ]
        print(f"FAISS index built: {self.index.ntotal} vectors, dim={self.dim}")
        return self

    def save(self, path: str = INDEX_PATH):
        with open(path, "wb") as f:
            pickle.dump({
                "chunks": self.chunks,
                "documents": self.documents,
                "tfidf": self.tfidf,
                "use_ollama": self.use_ollama,
                "ollama_model": self.ollama_model,
                "dim": self.dim,
            }, f)
        faiss.write_index(self.index, path + ".faiss")

    @classmethod
    def load(cls, path: str = INDEX_PATH):
        with open(path, "rb") as f:
            data = pickle.load(f)
        kb = cls(data["chunks"], data.get("ollama_model", "nomic-embed-text"))
        kb.tfidf = data.get("tfidf")
        kb.use_ollama = data.get("use_ollama", False)
        kb.dim = data.get("dim", 512)
        kb.index = faiss.read_index(path + ".faiss")
        kb.documents = data["documents"]
        return kb

    def _embed_query(self, query: str) -> np.ndarray:
        if self.use_ollama:
            emb = _ollama_embed([query], self.ollama_model)
        else:
            emb = self.tfidf.encode([query])
        return normalize(emb, norm="l2").astype("float32")

    def similarity_search(self, query: str, k: int = 4) -> list:
        q_emb = self._embed_query(query)
        scores, indices = self.index.search(q_emb, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            doc = Document(
                page_content=self.documents[idx].page_content,
                metadata={**self.documents[idx].metadata, "score": float(score)},
            )
            results.append(doc)
        return results


class SalesRetriever(BaseRetriever):
    """LangChain-compatible retriever wrapping SalesKnowledgeBase."""

    kb: SalesKnowledgeBase
    k: int = 4

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun = None
    ) -> List[Document]:
        return self.kb.similarity_search(query, k=self.k)


def build_retriever(csv_path: str = "sales_data.csv", k: int = 4):
    """Full pipeline: load CSV -> compute stats -> chunk -> embed -> retriever."""
    df = load_sales_data(csv_path)
    stats = compute_summary_statistics(df)
    chunks = build_knowledge_chunks(df, stats)
    kb = SalesKnowledgeBase(chunks).build()
    retriever = SalesRetriever(kb=kb, k=k)
    return retriever, stats


if __name__ == "__main__":
    retriever, stats = build_retriever()
    test_queries = [
        "What is the best performing product?",
        "Which region has the highest sales?",
        "Tell me about customer demographics",
        "What is the customer satisfaction score?",
    ]
    for q in test_queries:
        docs = retriever._get_relevant_documents(q)
        print(f"\nQuery: {q}")
        print(f"  -> Retrieved {len(docs)} chunks (top score: {docs[0].metadata.get('score', 0):.3f})")
        print(f"  -> {docs[0].page_content[:120]}...")
