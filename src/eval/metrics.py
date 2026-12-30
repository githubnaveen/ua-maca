"""Evaluation: Accuracy@k, Wilson CIs, McNemar, bootstrap, and latency."""

import time
from typing import Dict, List, Optional, Sequence, Tuple

import faiss
import numpy as np
import torch
from scipy.stats import binomtest, norm
from transformers import AutoModel, AutoTokenizer

from src.judge.filter import mean_pool


def wilson_ci(hits: Sequence[int], alpha: float = 0.05) -> Tuple[float, float, float]:
    """Compute (mean, lower, upper) Wilson score confidence interval."""
    arr = np.asarray(hits, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    p = float(np.mean(arr))
    z = float(norm.ppf(1.0 - alpha / 2.0))
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    return p, float(max(0.0, center - half)), float(min(1.0, center + half))


def mcnemar_test(hits_a: Sequence[int], hits_b: Sequence[int]) -> Dict[str, float]:
    """Exact McNemar test comparing two paired binary hit vectors."""
    a = np.asarray(hits_a, dtype=int)
    b = np.asarray(hits_b, dtype=int)
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    discordant = n10 + n01
    if discordant == 0:
        return {"n10": 0, "n01": 0, "p_value": 1.0}
    res = binomtest(min(n10, n01), n=discordant, p=0.5, alternative="two-sided")
    return {"n10": n10, "n01": n01, "p_value": float(res.pvalue)}


def bootstrap_ci(
    hits: Sequence[int],
    n_samples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute (mean, lower, upper) percentile bootstrap CI."""
    arr = np.asarray(hits, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_samples, n))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return float(arr.mean()), lo, hi


def evaluate_dense_model(
    model_path: str,
    eval_df,
    corpus_texts: List[str],
    corpus_ids: List[str],
    ks: Tuple[int, ...] = (1, 3, 5),
    batch_size: int = 64,
    max_length: int = 256,
    device: Optional[torch.device] = None,
) -> Dict:
    """Evaluate a dense bi-encoder on eval_df and return metrics, hits, and latency."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(model_path)
    mdl = AutoModel.from_pretrained(model_path).to(device)
    mdl.eval()

    def encode_batch(texts: List[str]) -> np.ndarray:
        embs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = tok(
                    texts[i : i + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(device)
                e = mean_pool(mdl(**enc), enc["attention_mask"])
                embs.append(e.cpu().numpy())
        return np.vstack(embs).astype("float32")

    doc_embs = encode_batch(corpus_texts)
    index = faiss.IndexFlatIP(doc_embs.shape[1])
    index.add(doc_embs)

    queries = eval_df["Question"].tolist()
    t0 = time.perf_counter()
    q_embs = encode_batch(queries)
    _, idxs = index.search(q_embs, max(ks))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    hits = {k: [] for k in ks}
    for row_i, retrieved in enumerate(idxs):
        true_id = eval_df.iloc[row_i]["faq_id"]
        ret_ids = [corpus_ids[j] for j in retrieved]
        for k in ks:
            hits[k].append(int(true_id in ret_ids[:k]))

    summary = {
        f"acc@{k}": float(np.mean(hits[k])) for k in ks
    }
    summary["latency_ms_per_query"] = elapsed_ms / max(len(queries), 1)
    summary["hits"] = hits
    return summary


def hierarchical_bootstrap_ci(
    hits_by_seed: Sequence[Sequence[int]],
    n_samples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Two-stage hierarchical bootstrap over seeds and queries."""
    mat = np.asarray(hits_by_seed, dtype=np.float64)
    n_seeds, n_queries = mat.shape
    if n_seeds == 0 or n_queries == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_samples, dtype=np.float64)
    for b in range(n_samples):
        s_idx = rng.integers(0, n_seeds, size=n_seeds)
        q_idx = rng.integers(0, n_queries, size=n_queries)
        boot_means[b] = mat[np.ix_(s_idx, q_idx)].mean()
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return float(mat.mean()), lo, hi


def evaluate_cross_encoder_reranker(
    first_stage_model: str,
    cross_encoder_model: str,
    eval_df,
    corpus_texts: List[str],
    corpus_ids: List[str],
    top_k_rerank: int = 15,
    ks: Tuple[int, ...] = (1, 3, 5),
    batch_size: int = 64,
    max_length: int = 256,
    device: Optional[torch.device] = None,
) -> Dict:
    """Evaluate an online cross-encoder reranker over top_k_rerank dense candidates."""
    from sentence_transformers import CrossEncoder

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(first_stage_model)
    mdl = AutoModel.from_pretrained(first_stage_model).to(device)
    mdl.eval()

    def encode_batch(texts: List[str]) -> np.ndarray:
        embs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = tok(
                    texts[i : i + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(device)
                e = mean_pool(mdl(**enc), enc["attention_mask"])
                embs.append(e.cpu().numpy())
        return np.vstack(embs).astype("float32")

    doc_embs = encode_batch(corpus_texts)
    index = faiss.IndexFlatIP(doc_embs.shape[1])
    index.add(doc_embs)

    ce = CrossEncoder(cross_encoder_model, device=str(device))
    queries = eval_df["Question"].tolist()

    t0 = time.perf_counter()
    q_embs = encode_batch(queries)
    _, idxs = index.search(q_embs, top_k_rerank)

    hits = {k: [] for k in ks}
    for row_i, cand_idxs in enumerate(idxs):
        q_text = queries[row_i]
        pairs = [(q_text, corpus_texts[j]) for j in cand_idxs]
        scores = ce.predict(pairs)
        reranked = [
            corpus_ids[cand_idxs[idx]]
            for idx in np.argsort(-np.asarray(scores))
        ]
        true_id = eval_df.iloc[row_i]["faq_id"]
        for k in ks:
            hits[k].append(int(true_id in reranked[:k]))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    summary = {f"acc@{k}": float(np.mean(hits[k])) for k in ks}
    summary["latency_ms_per_query"] = elapsed_ms / max(len(queries), 1)
    summary["hits"] = hits
    return summary
