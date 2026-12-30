"""Dual-view dense candidate retrieval (bge-large-en-v1.5) + RRF."""

from src.candidates.retriever import (
    DualViewRRFRetriever,
    format_candidates_for_teacher,
    load_bankfaqs,
)

__all__ = [
    "DualViewRRFRetriever",
    "format_candidates_for_teacher",
    "load_bankfaqs",
]
