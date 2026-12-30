"""Teacher-verified N_safe judge, uncertainty weighting, and Round-2 mining."""

from typing import Dict, List, Optional

import faiss
import numpy as np
import torch


def mean_pool(out, mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token embeddings with attention mask and L2-normalize."""
    expanded = mask.unsqueeze(-1).expand(out[0].size()).float()
    summed = (out[0] * expanded).sum(1)
    counts = torch.clamp(expanded.sum(1), min=1e-9)
    return torch.nn.functional.normalize(summed / counts, p=2, dim=1)


def compute_listwise_entropy_weight(
    teacher_list: List[Dict], tau_ent: float = 0.15
) -> float:
    """Compute confidence weight 1 - normalized Shannon entropy over teacher scores."""
    scores = np.array(
        [float(c.get("relevance_score", 0.0)) for c in teacher_list], dtype=np.float64
    )
    if len(scores) <= 1:
        return 1.0
    logits = (scores - np.max(scores)) / tau_ent
    probs = np.exp(logits) / np.sum(np.exp(logits))
    entropy = -np.sum(probs * np.log(probs + 1e-12)) / np.log(len(scores))
    return float(1.0 - entropy)


def compute_adaptive_entropy_weight(
    teacher_list: List[Dict], tau_ent: float = 0.15, rho_0: float = 2.0
) -> float:
    """Cardinality-adaptive entropy weight: softens rho_q = rho_0 / max(1, |P_q|) for multi-relevant slates."""
    raw_w = compute_listwise_entropy_weight(teacher_list, tau_ent=tau_ent)
    n_pos = sum(
        1 for c in teacher_list if c.get("label") in ("exact", "partial")
    )
    rho_q = rho_0 / max(1, n_pos)
    return float(raw_w ** rho_q)


def compute_perm_var_weight(
    teacher_list: List[Dict], pos_id: str, neg_id: str, lam: float = 2.0
) -> float:
    """Compute 2-pass permutation variance weight exp(-lambda * (var_pos + var_neg))."""
    t_map = {c["faq_id"]: c for c in teacher_list}
    var_pos = float(t_map.get(pos_id, {}).get("var", 0.0))
    var_neg = float(t_map.get(neg_id, {}).get("var", 0.0))
    return float(np.exp(-lam * (var_pos + var_neg)))


def maca_judge_safe(
    teacher_list: List[Dict],
    student_list: List[Dict],
    topic_map: Dict[str, str],
    gamma: float = 0.1,
    m_max: float = 1.0,
) -> Optional[Dict]:
    """Select positive and teacher-verified N_safe hard negative, returning delta_T."""
    sorted_t = sorted(
        teacher_list, key=lambda x: float(x.get("relevance_score", 0.0)), reverse=True
    )
    exacts = [c for c in sorted_t if c.get("label") == "exact"]
    partials = [c for c in sorted_t if c.get("label") == "partial"]
    pos = exacts[0] if exacts else (partials[0] if partials else None)
    if not pos:
        return None

    pos_id = pos["faq_id"]
    pos_topic = topic_map.get(pos_id, "banking")
    t_map = {c["faq_id"]: c for c in sorted_t}

    verified_neg = [
        s
        for s in student_list
        if s["faq_id"] != pos_id
        and s["faq_id"] in t_map
        and t_map[s["faq_id"]].get("label") not in ("exact", "partial")
    ]
    near_misses = [s for s in verified_neg if s.get("topic") == pos_topic]
    if near_misses:
        neg = near_misses[0]
    elif verified_neg:
        neg = verified_neg[0]
    else:
        return None

    s_t_pos = float(pos["relevance_score"])
    s_t_neg = float(t_map[neg["faq_id"]].get("relevance_score", 0.0))
    delta_t = float(np.clip(s_t_pos - max(s_t_neg, gamma), -m_max, m_max))
    return {"pos_id": pos_id, "neg_id": neg["faq_id"], "delta_T": delta_t}


def mine_triplets(
    model,
    tokenizer,
    teacher_cache: List[Dict],
    corpus_texts: List[str],
    corpus_ids: List[str],
    corpus_topics: List[str],
    topic_map: Dict[str, str],
    device: torch.device,
    k_s: int = 15,
    uncertainty_mode: str = "entropy",
    tau_ent: float = 0.15,
    rho: float = 2.0,
    lam: float = 2.0,
    gamma: float = 0.1,
    m_max: float = 1.0,
    batch_size: int = 64,
    max_length: int = 256,
) -> List[Dict]:
    """Re-index corpus with current student and mine N_safe weighted triplets."""
    model.eval()

    def encode_batch(texts: List[str]) -> np.ndarray:
        embs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                tok = tokenizer(
                    texts[i : i + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(device)
                embs.append(mean_pool(model(**tok), tok["attention_mask"]).cpu().numpy())
        return np.vstack(embs).astype("float32")

    doc_embs = encode_batch(corpus_texts)
    q_embs = encode_batch([item["query"] for item in teacher_cache])

    index = faiss.IndexFlatIP(doc_embs.shape[1])
    index.add(doc_embs)
    scores, idxs = index.search(q_embs, k_s)

    triplets = []
    for i, item in enumerate(teacher_cache):
        s_list = [
            {
                "faq_id": corpus_ids[j],
                "student_score": float(s),
                "topic": corpus_topics[j],
            }
            for j, s in zip(idxs[i], scores[i])
        ]
        res = maca_judge_safe(
            item["teacher_list"], s_list, topic_map=topic_map, gamma=gamma, m_max=m_max
        )
        if not res:
            continue

        if uncertainty_mode == "entropy":
            raw_w = compute_listwise_entropy_weight(
                item["teacher_list"], tau_ent=tau_ent
            )
            weight = float(raw_w ** rho)
        elif uncertainty_mode == "adaptive_entropy":
            weight = compute_adaptive_entropy_weight(
                item["teacher_list"], tau_ent=tau_ent, rho_0=rho
            )
        elif uncertainty_mode == "perm_var":
            weight = compute_perm_var_weight(
                item["teacher_list"], res["pos_id"], res["neg_id"], lam=lam
            )
        else:
            weight = 1.0

        slate_ids = [c["faq_id"] for c in item["teacher_list"] if c.get("faq_id")]
        slate_scores = [
            float(c.get("relevance_score", 0.0))
            for c in item["teacher_list"]
            if c.get("faq_id")
        ]
        triplets.append(
            {
                **res,
                "query": item["query"],
                "weight": weight,
                "slate_ids": slate_ids,
                "slate_scores": slate_scores,
            }
        )
    return triplets
