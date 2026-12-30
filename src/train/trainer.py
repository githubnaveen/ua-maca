"""UA-MetaFusion training loop (MNRL + RCMA with batch-normalized weighting)."""

import os
import random
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from src.judge.filter import mean_pool, mine_triplets


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class UAMACADataset(Dataset):
    """Dataset of mined (query, pos, neg, delta_T, weight) tuples."""

    def __init__(self, data: List[Dict], faq_texts: Dict[str, str]) -> None:
        self.data = data
        self.faq_texts = faq_texts

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        t = self.data[idx]
        return (
            t["query"],
            self.faq_texts[t["pos_id"]],
            self.faq_texts[t["neg_id"]],
            t["delta_T"],
            t["weight"],
        )


def train_ua_maca(
    teacher_cache: List[Dict],
    faq_texts: Dict[str, str],
    corpus_texts: List[str],
    corpus_ids: List[str],
    corpus_topics: List[str],
    topic_map: Dict[str, str],
    save_dir: str,
    student_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    use_uncertainty: bool = True,
    uncertainty_mode: str = "entropy",
    use_iterative: bool = False,
    refresh_epoch: int = 2,
    beta: float = 5.0,
    tau_ent: float = 0.15,
    rho: float = 2.0,
    lam: float = 2.0,
    k_s: int = 15,
    gamma: float = 0.1,
    m_max: float = 1.0,
    scale: float = 20.0,
    lr: float = 2e-5,
    batch_size: int = 64,
    epochs: int = 4,
    max_length: int = 256,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> str:
    """Train student retriever with UA-MetaFusion loss and save checkpoint."""
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(student_model_name)
    mdl = AutoModel.from_pretrained(student_model_name).to(device)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr)
    ce_none = nn.CrossEntropyLoss(reduction="none")

    mode = uncertainty_mode if use_uncertainty else "none"
    triplets = mine_triplets(
        model=mdl,
        tokenizer=tok,
        teacher_cache=teacher_cache,
        corpus_texts=corpus_texts,
        corpus_ids=corpus_ids,
        corpus_topics=corpus_topics,
        topic_map=topic_map,
        device=device,
        k_s=k_s,
        uncertainty_mode=mode,
        tau_ent=tau_ent,
        rho=rho,
        lam=lam,
        gamma=gamma,
        m_max=m_max,
        max_length=max_length,
    )

    for ep in range(epochs):
        if use_iterative and ep == refresh_epoch:
            triplets = mine_triplets(
                model=mdl,
                tokenizer=tok,
                teacher_cache=teacher_cache,
                corpus_texts=corpus_texts,
                corpus_ids=corpus_ids,
                corpus_topics=corpus_topics,
                topic_map=topic_map,
                device=device,
                k_s=k_s,
                uncertainty_mode=mode,
                tau_ent=tau_ent,
                rho=rho,
                lam=lam,
                gamma=gamma,
                m_max=m_max,
                max_length=max_length,
            )

        loader = DataLoader(
            UAMACADataset(triplets, faq_texts), batch_size=batch_size, shuffle=True
        )
        mdl.train()
        total_loss = 0.0

        for q, p, n, dt, w in loader:
            dt = dt.to(device).float()
            w = w.to(device).float()

            def enc(txts):
                t = tok(
                    list(txts),
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(device)
                return mean_pool(mdl(**t), t["attention_mask"])

            q_e, p_e, n_e = enc(q), enc(p), enc(n)
            logits = torch.matmul(q_e, torch.cat([p_e, n_e], dim=0).T) * scale
            per_mnrl = ce_none(logits, torch.arange(q_e.size(0), device=device))
            per_rcma = (((q_e * p_e).sum(-1) - (q_e * n_e).sum(-1)) - dt) ** 2

            if use_uncertainty:
                w_norm = w / (w.mean() + 1e-8)
                loss = (w_norm * (per_mnrl + beta * per_rcma)).mean()
            else:
                loss = (per_mnrl + beta * per_rcma).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(len(loader), 1)
        print(f"Epoch {ep + 1}/{epochs} | Loss: {avg_loss:.4f}")

    os.makedirs(save_dir, exist_ok=True)
    mdl.save_pretrained(save_dir)
    tok.save_pretrained(save_dir)
    return save_dir
