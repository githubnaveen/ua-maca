# UA-MACA: Uncertainty-Aware Metadata-Aware Cross-Model Alignment

Official implementation and reproducibility artifacts for **UA-MACA**, a single-pass, local open-weight distillation framework for dense retrieval in regulated banking and financial domains.

**Authors:** Naveen Mekala, Nenavath Srinivas Naik  
**Affiliation:** Department of Computer Science and Engineering, Indian Institute of Information Technology, Design and Manufacturing (IIITDM), Kurnool, Andhra Pradesh, India.

---

## Overview

Building upon the foundational **MACA** framework (Gudipudi et al., 2026), **UA-MACA** eliminates proprietary LLM API dependencies by distilling a local open-weight teacher (`Qwen2.5-3B-Instruct`) into a lightweight dense retriever (`all-MiniLM-L6-v2`) on a single free-tier Google Colab T4 GPU (16 GB VRAM).

### Key Contributions
1. **Zero-API Local Distillation:** Replaces commercial API teachers with local `Qwen2.5-3B-Instruct` scoring on consumer hardware.
2. **Permutation-Variance Diagnostic:** Empirical analysis over 2,377 scored candidates reveals that 2-pass permutation variance is degenerate for small greedy teachers (**75.7% zero variance**, mean `0.00295`).
3. **Single-Pass Listwise Entropy Weighting:** Replaces 2-pass permutation variance with normalized Shannon entropy over the teacher's listwise relevance distribution, **halving offline LLM compute** while improving top-k recall.
4. **Teacher-Verified Negative Filtering ($\mathcal{N}_{\text{safe}}$):** Restricts hard-negative selection strictly to teacher-scored non-relevant candidates to prevent false-negative corruption.

---

## Verified Results (BankFAQs, 575 Cached Queries, 250 Eval Queries)

| Model Variant | Offline LLM Passes | Acc@1 | Acc@3 | Acc@5 |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline MiniLM** (`all-MiniLM-L6-v2`) | 0 | 0.588 | 0.756 | 0.764 |
| **Base MACA** (`+MF`, $\beta=5$) | 1 | **0.640** | 0.776 | 0.776 |
| **UA-MACA (Permutation Variance)** | 2 | **0.640** | 0.776 | 0.776 |
| **UA-MACA (Listwise Entropy — Ours)** | **1** | **0.640** | **0.784** | **0.784** |
| **UA-MACA (Entropy + Round-2 Refresh)** | 1 | 0.636 | 0.776 | 0.776 |

---

## Quick Reproduction

### 1. Download the Dataset
Download `BankFAQs.csv` from Kaggle:  
https://www.kaggle.com/datasets/somanathkshirasagar/bankfaqs

*(Note: The raw dataset is excluded from this repository to respect dataset licensing.)*

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run in Google Colab (T4 GPU)
1. Upload `notebooks/ua_maca_colab.ipynb` to Google Colab and select **Runtime -> Change runtime type -> T4 GPU**.
2. Place `BankFAQs.csv` in your project directory.
3. **Fast Reproduction (~3 minutes):** Use the provided `outputs/teacher_cache.json` (575 pre-scored queries) and run the training and evaluation cells directly—no LLM inference required.
4. **Full From-Scratch Run:** Run the teacher-scoring cell to regenerate `teacher_cache.json` using `Qwen/Qwen2.5-3B-Instruct`.

---

## Citation

If you use this code or cached teacher outputs, please cite both this work and the foundational MACA paper:

```bibtex
@article{mekala2027uamaca,
  title={UA-MACA: Uncertainty-Aware Metadata-Aware Cross-Model Alignment via Single-Pass Listwise Entropy Distillation},
  author={Mekala, Naveen and Naik, Nenavath Srinivas},
  journal={Manuscript under preparation},
  year={2027}
}
```

**Foundational Framework:**  
Gudipudi et al. (2026), *Metadata-Aware Cross-Model Alignment (MACA)*.

---

## License
This project is released under the MIT License. See `LICENSE` for details.
