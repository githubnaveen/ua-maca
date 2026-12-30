"""Local Qwen2.5-3B-Instruct FP16 teacher scorer, JSON repair, and caching."""

import json
import os
import random
import re
from typing import Dict, List, Optional

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.candidates.retriever import DualViewRRFRetriever, format_candidates_for_teacher

TEACHER_PROMPT = """You are a metadata-aware banking FAQ re-ranker.
Query: "{query}"
Candidates:
{candidates_json}

For each candidate, infer query intent/topic/entities, compute:
- coverage in [0, 1]
- metadata overlap in [0, 1] (intent, topic, subtopic, entities)
- relevance_score = 0.65 * coverage + 0.35 * metadata
Assign label: "exact", "partial", "less_relevant", or "irrelevant".

Return ONLY valid JSON:
{{"results": [{{"faq_id": "F0", "label": "exact", "relevance_score": 0.90}}]}}
"""


def parse_teacher_json(raw_text: str) -> List[Dict]:
    """Extract and repair JSON results list from raw LLM generation."""
    match = re.search(r"(\{.*\}|\[.*\])", raw_text, re.DOTALL)
    if not match:
        return []
    blob = match.group(1)
    # Minimal repair for trailing commas before closing brackets/braces
    blob = re.sub(r",\s*([}\]])", r"\1", blob)
    parsed = json.loads(blob)
    if isinstance(parsed, list):
        return parsed
    return parsed.get("results", [])


class LocalQwenTeacher:
    """Wrapper around Qwen2.5-3B-Instruct FP16 for listwise FAQ scoring."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-3B-Instruct",
        dtype: torch.dtype = torch.float16,
        device_map: str = "auto",
        max_new_tokens: int = 512,
    ) -> None:
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, device_map=device_map
        )

    def score_candidates(self, query: str, candidates_min: List[Dict]) -> List[Dict]:
        """Score a list of minimal candidate dicts for a single query."""
        prompt_text = TEACHER_PROMPT.format(
            query=query, candidates_json=json.dumps(candidates_min)
        )
        messages = [
            {
                "role": "system",
                "content": "You are a banking FAQ re-ranker. Output ONLY valid JSON.",
            },
            {"role": "user", "content": prompt_text},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )
        gen = self.tokenizer.decode(
            out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        return parse_teacher_json(gen)

    def close(self) -> None:
        """Free teacher model VRAM."""
        del self.model
        del self.tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_teacher_cache(
    train_df,
    retriever: DualViewRRFRetriever,
    teacher: LocalQwenTeacher,
    cache_path: str,
    top_k: int = 8,
    two_pass_perm: bool = False,
    checkpoint_every: int = 25,
) -> List[Dict]:
    """Score queries and checkpoint teacher_cache.json to disk/Drive."""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            teacher_cache = json.load(f)
    else:
        teacher_cache = []

    done_ids = {item["faq_id"] for item in teacher_cache}

    for _, row in tqdm(train_df.iterrows(), total=len(train_df)):
        if row["faq_id"] in done_ids:
            continue
        query = row["Question"]
        cands = retriever.retrieve(query, top_k=top_k)
        cands_min = format_candidates_for_teacher(cands)

        try:
            t_list_1 = teacher.score_candidates(query, cands_min)
            if two_pass_perm:
                cands_shuf = cands_min.copy()
                random.shuffle(cands_shuf)
                t_list_2 = teacher.score_candidates(query, cands_shuf)

                s1 = {c["faq_id"]: float(c.get("relevance_score", 0.0)) for c in t_list_1}
                s2 = {c["faq_id"]: float(c.get("relevance_score", 0.0)) for c in t_list_2}
                merged = []
                for c in t_list_1:
                    fid = c["faq_id"]
                    v1 = s1.get(fid, 0.0)
                    v2 = s2.get(fid, v1)
                    merged.append(
                        {
                            "faq_id": fid,
                            "label": c.get("label", "irrelevant"),
                            "relevance_score": (v1 + v2) / 2.0,
                            "var": ((v1 - v2) ** 2) / 4.0,
                        }
                    )
            else:
                merged = [
                    {
                        "faq_id": c["faq_id"],
                        "label": c.get("label", "irrelevant"),
                        "relevance_score": float(c.get("relevance_score", 0.0)),
                        "var": 0.0,
                    }
                    for c in t_list_1
                ]

            teacher_cache.append(
                {"faq_id": row["faq_id"], "query": query, "teacher_list": merged}
            )
        except Exception as exc:
            print(f"Skipped {row['faq_id']}: {exc}")

        if len(teacher_cache) % checkpoint_every == 0:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(teacher_cache, f)

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(teacher_cache, f)
    return teacher_cache


def permutation_variance_stats(teacher_cache: List[Dict]) -> Dict[str, float]:
    """Compute diagnostic statistics over 2-pass permutation variances."""
    vars_list = [
        float(c.get("var", 0.0))
        for item in teacher_cache
        for c in item.get("teacher_list", [])
    ]
    if not vars_list:
        return {"count": 0, "zero_pct": 0.0, "mean": 0.0, "max": 0.0, "p90": 0.0}
    arr = np.array(vars_list, dtype=np.float64)
    return {
        "count": len(vars_list),
        "zero_pct": float(100.0 * np.mean(arr == 0.0)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
        "p90": float(np.percentile(arr, 90)),
    }
