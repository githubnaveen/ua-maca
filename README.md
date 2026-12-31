# UA-MACA: Uncertainty-Aware Metadata-Aware Cross-Model Alignment

Official implementation and reproducibility artifacts for **UA-MACA**, an empirical and algorithmic study of single-pass uncertainty-aware LLM distillation for efficient enterprise retrieval on a single commodity GPU (Google Colab T4, 16 GB VRAM).

**Authors:** Naveen Mekala, Nenavath Srinivas Naik  
**Affiliation:** Department of Computer Science and Engineering, Indian Institute of Information Technology, Design and Manufacturing (IIITDM), Kurnool, Andhra Pradesh, India.

---

## Repository Structure

```text
ua-maca/
├── configs/
│   ├── ablations_v0_v7.yaml      # V0–V7 hyperparameters (beta, tau_ent, rho, lambda)
│   ├── bankfaqs_575.yaml         # 575-query Stage II T4 cache config
│   ├── bankfaqs_full_1523.yaml   # 1,522-query Stage III full-split config
│   ├── multiseed_eval.yaml       # Multi-seed, k_S=15, Wilson CI / McNemar / bootstrap settings
│   └── q1_experiments.yaml       # V8/V9 adaptive entropy + ListKL, baselines, BEIR scale
├── src/
│   ├── candidates/               # Dual-view bge-large-en-v1.5 + RRF (k_rrf=60, K=8)
│   ├── teacher/                  # Local Qwen2.5-3B-Instruct FP16 scorer + JSON repair
│   ├── judge/                    # Teacher-verified N_safe filter, entropy & adaptive weights
│   ├── train/                    # UA-MetaFusion loss (MNRL + RCMA + ListKL, batch norm)
│   └── eval/                     # Accuracy@k, Wilson CIs, McNemar, bootstrap, latency
├── notebooks/
│   ├── 01_teacher_cache.ipynb         # Thin Colab entrypoint for teacher caching
│   ├── 02_ablations_multiseed.ipynb   # V0–V7 ablations & multi-seed evaluation
│   ├── 03_scale_baselines.ipynb       # Full-split scaling & dense/BM25 baselines
│   └── 04_q1_experiments.ipynb        # V8/V9, no-teacher, cross-encoder, BEIR FiQA/NFCorpus
├── outputs/
│   └── teacher_cache.json        # Pre-scored 575-query Stage II BankFAQs cache
├── results/
│   ├── metrics/                  # Compact CSV summaries (BankFAQs & BEIR)
│   └── tables/                   # Generated LaTeX table snippets
├── paper/
│   ├── UA-MACA.tex               # Manuscript LaTeX source
│   └── refs.bib                  # Bibliography
└── response_to_reviewers/        # Revision audit log
```

---

## Quick Reproduction (Google Colab T4 GPU)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Datasets & Drive Convention
- **BankFAQs:** Download `BankFAQs.csv` from [Kaggle](https://www.kaggle.com/datasets/somanathkshirasagar/bankfaqs) and place it at `/content/drive/MyDrive/ua-maca-artifacts/data/BankFAQs.csv` (raw dataset excluded from Git for licensing).
- **BEIR (`FiQA-2018`, `NFCorpus`):** Automatically downloaded via `beir.util.download_and_unzip` in `notebooks/04_q1_experiments.ipynb` using `split='train'` (disjoint from `split='test'`).
- **Heavy artifacts** (`teacher_cache/`, `checkpoints/`, `faiss_indices/`) are stored on Google Drive under `/content/drive/MyDrive/ua-maca-artifacts/`.

### 3. Run Notebooks
- **Fast Stage II Reproduction:** Use the included `outputs/teacher_cache.json` (575 pre-scored queries) with `notebooks/02_ablations_multiseed.ipynb`.
- **Full-Scale, Baselines, V8/V9 & BEIR:** Run `notebooks/04_q1_experiments.ipynb` on Colab T4.

---

## Citation

```bibtex
@article{mekala2027uamaca,
  title={UA-MACA: An empirical and algorithmic study of single-pass uncertainty-aware LLM distillation for efficient enterprise retrieval},
  author={Mekala, Naveen and Naik, Nenavath Srinivas},
  journal={Manuscript under preparation},
  year={2027}
}
```

**Foundational Framework:**  
Gudipudi et al. (2026), *Metadata-Aware Cross-Model Alignment (MACA)*, PAKDD 2026.

## License
Released under the MIT License. See [LICENSE](LICENSE).
