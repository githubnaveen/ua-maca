"""Dual-view dense candidate retrieval (bge-large-en-v1.5) + RRF."""

from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


def load_bankfaqs(csv_path: str) -> pd.DataFrame:
    """Load BankFAQs CSV and assign deterministic faq_id and topic columns."""
    df = pd.read_csv(csv_path).dropna().reset_index(drop=True)
    df["faq_id"] = [f"F{i}" for i in range(len(df))]
    df["topic"] = df["Class"] if "Class" in df.columns else "banking"
    return df


class DualViewRRFRetriever:
    """Builds q->Q and q->A FAISS IP indices and fuses rankings with RRF."""

    def __init__(
        self,
        df: pd.DataFrame,
        model_name: str = "BAAI/bge-large-en-v1.5",
        device: Optional[str] = None,
        k_rrf: int = 60,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.k_rrf = k_rrf
        self.embedder = SentenceTransformer(model_name, device=device)

        q_embs = self.embedder.encode(
            self.df["Question"].tolist(),
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype("float32")
        a_embs = self.embedder.encode(
            self.df["Answer"].tolist(),
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype("float32")

        dim = q_embs.shape[1]
        self.index_q = faiss.IndexFlatIP(dim)
        self.index_q.add(q_embs)
        self.index_a = faiss.IndexFlatIP(dim)
        self.index_a.add(a_embs)

    def retrieve(self, query: str, top_k: int = 8) -> List[Dict]:
        """Return top_k fused candidate rows as dictionaries."""
        qv = self.embedder.encode([query], normalize_embeddings=True).astype("float32")
        _, idx_q = self.index_q.search(qv, top_k)
        _, idx_a = self.index_a.search(qv, top_k)

        scores: Dict[int, float] = {}
        for rank, idx in enumerate(idx_q[0], start=1):
            scores[int(idx)] = scores.get(int(idx), 0.0) + 1.0 / (self.k_rrf + rank)
        for rank, idx in enumerate(idx_a[0], start=1):
            scores[int(idx)] = scores.get(int(idx), 0.0) + 1.0 / (self.k_rrf + rank)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [self.df.iloc[i].to_dict() for i, _ in ranked]


def format_candidates_for_teacher(
    candidates: List[Dict], answer_chars: int = 200
) -> List[Dict]:
    """Minimize candidate dicts for the teacher prompt."""
    return [
        {
            "faq_id": c["faq_id"],
            "topic": c["topic"],
            "question": c["Question"],
            "answer": str(c["Answer"])[:answer_chars],
        }
        for c in candidates
    ]
