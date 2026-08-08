"""
Local, in-memory embedding retriever.

Deliberately not using a vector DB (Chroma/FAISS/etc) since the assignment
says one isn't required and the corpus here is ~40 passages -- a numpy
cosine-similarity scan over in-memory embeddings is simpler, has zero moving
parts, and is fast enough that adding a vector DB would be over-engineering
for this scale. This is a design trade-off worth calling out in the video.

Model: sentence-transformers/all-MiniLM-L6-v2
  - 22M params, CPU-friendly, ~80MB download, well-established for short-passage
    semantic search. Good default when hardware is unknown/constrained.
"""
from __future__ import annotations
from typing import List, Dict, Any
import numpy as np

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class Retriever:
    def __init__(self, passages: List[Dict[str, Any]], model_name: str = EMBEDDING_MODEL_NAME):
        from sentence_transformers import SentenceTransformer  # local import: keeps module importable w/o the dep during tests
        self.model_name = model_name
        self.passages = passages
        self.model = SentenceTransformer(model_name)
        texts = [p["passage"] for p in passages]
        self.embeddings = self.model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )

    def search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        q_emb = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        scores = self.embeddings @ q_emb  # cosine sim, since embeddings are normalized
        top_idx = np.argsort(-scores)[:top_k]
        results = []
        for i in top_idx:
            p = dict(self.passages[i])
            p["score"] = float(scores[i])
            results.append(p)
        return results
