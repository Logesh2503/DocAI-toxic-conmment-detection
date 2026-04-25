"""
RAG (Retrieval-Augmented Generation) Engine for Document Q&A.
Uses sentence-transformers for embeddings and FAISS for vector search.
"""
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from utils.document_processor import chunk_text
import re

# Lightweight, fast model good for semantic search
EMBED_MODEL = "all-MiniLM-L6-v2"

_embed_model = None


def load_embed_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL)
    return _embed_model


class DocumentIndex:
    """FAISS-backed vector index for document chunks."""

    def __init__(self):
        self.chunks: list[str] = []
        self.index = None
        self.dimension = 384  # all-MiniLM-L6-v2 dimension

    def build(self, text: str, chunk_size: int = 400, overlap: int = 60):
        """Build index from raw document text."""
        model = load_embed_model()
        self.chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        if not self.chunks:
            raise ValueError("No text chunks could be extracted from the document.")
        embeddings = model.encode(self.chunks, show_progress_bar=False, normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype=np.float32)
        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner product = cosine on normalized vecs
        self.index.add(embeddings)

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Retrieve top-k most relevant chunks for a query."""
        if self.index is None or len(self.chunks) == 0:
            return []
        model = load_embed_model()
        q_emb = model.encode([query], normalize_embeddings=True)
        q_emb = np.array(q_emb, dtype=np.float32)
        scores, indices = self.index.search(q_emb, min(top_k, len(self.chunks)))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append((self.chunks[idx], float(score)))
        return results

    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0

    def stats(self) -> dict:
        return {
            "total_chunks": len(self.chunks),
            "index_ready": self.is_ready(),
            "embed_model": EMBED_MODEL
        }


def generate_answer(query: str, context_chunks: list[tuple[str, float]]) -> str:
    """
    Generate a grounded answer from retrieved context chunks.
    Uses extractive + abstractive synthesis (no external LLM API needed).
    """
    if not context_chunks:
        return "I couldn't find relevant information in the document to answer your question."

    # Combine top context
    combined_context = "\n\n---\n\n".join([chunk for chunk, _ in context_chunks[:4]])

    # Simple extractive answer: find sentences most relevant to query
    query_words = set(re.sub(r'[^\w\s]', '', query.lower()).split())
    sentences = re.split(r'(?<=[.!?])\s+', combined_context)

    # Score sentences by keyword overlap with query
    scored = []
    for sent in sentences:
        sent_words = set(re.sub(r'[^\w\s]', '', sent.lower()).split())
        overlap = len(query_words & sent_words)
        if len(sent.strip()) > 20:
            scored.append((sent.strip(), overlap))

    scored.sort(key=lambda x: x[1], reverse=True)

    # Build answer from top relevant sentences
    top_sentences = [s for s, _ in scored[:5] if s]

    if not top_sentences:
        # Fallback: return first chunk
        return combined_context[:800] + "..."

    answer = " ".join(top_sentences)

    # Add a prefix based on query type
    q_lower = query.lower()
    if q_lower.startswith("what"):
        prefix = "Based on the document: "
    elif q_lower.startswith("how"):
        prefix = "According to the document: "
    elif q_lower.startswith("why"):
        prefix = "The document explains: "
    elif q_lower.startswith("who"):
        prefix = "As mentioned in the document: "
    elif q_lower.startswith("when"):
        prefix = "The document indicates: "
    elif q_lower.startswith("where"):
        prefix = "Per the document: "
    else:
        prefix = "From the document: "

    return prefix + answer


def answer_question(query: str, doc_index: DocumentIndex, top_k: int = 5) -> dict:
    """
    Full RAG pipeline: retrieve + generate answer.

    Returns:
        dict with 'answer', 'sources', 'confidence'
    """
    if not doc_index.is_ready():
        return {
            "answer": "Please upload and process a document first.",
            "sources": [],
            "confidence": 0.0
        }

    results = doc_index.search(query, top_k=top_k)
    if not results:
        return {
            "answer": "No relevant content found in the document for your query.",
            "sources": [],
            "confidence": 0.0
        }

    answer = generate_answer(query, results)
    confidence = float(np.mean([score for _, score in results[:3]]))

    return {
        "answer": answer,
        "sources": results,
        "confidence": min(confidence, 1.0)
    }
