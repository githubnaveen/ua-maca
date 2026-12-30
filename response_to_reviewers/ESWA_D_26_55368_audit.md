# Revision & Resubmission Audit Log — ESWA-D-26-55368

## Editor Critique 1: Incremental extension / entropy component does not improve results significantly
- **Root Cause Identified:** In the initial submission, fixed-exponent listwise entropy ($\rho = 2.0$) matched uniform Base MACA on BankFAQs ($0.616$ vs.\ $0.620$ Acc@1) and *underperformed* uniform Base MACA on multi-relevant **NFCorpus** ($0.319$ vs.\ $0.321$ nDCG@10, $p = 0.0134$) because multiple valid candidates flatten the softmax distribution.
- **Methodological Fix Implemented (`V8` & `V9`):**
  - Introduced **Cardinality-Adaptive Entropy** ($\rho_q = \rho_0 / \max(1, |P_q|)$, Eq. in Section 3.3), which keeps sharp $\rho_q = 2.0$ for single-answer FAQs and softens to $\rho_q \le 1.0$ when $|P_q| \ge 2$, plus **Listwise Soft-Slate KL** (`V9`).
- **Observed Result (`results/metrics/q1_beir_runs.csv`):**
  - On **NFCorpus** (3 seeds), `V8` achieves **$0.323 \pm 0.001$ nDCG@10** and **$0.525 \pm 0.004$ MRR@10**, and `V9` achieves **$0.323 \pm 0.001$ nDCG@10** and **$0.526 \pm 0.003$ MRR@10**—surpassing both fixed-$\rho$ UA-MACA ($0.319$ / $0.514$) and uniform Base MACA ($0.321$ / $0.514$, $+0.012$ MRR@10).
  - On **BankFAQs** (3 seeds, 575q cache), `V9` achieves **$0.640 \pm 0.000$ Acc@1** (zero seed variance).

## Editor Critique 2: Demonstrate benefit over no-teacher and uniform-weighting baselines
- **Added 3-seed Supervised Gold-Pair MiniLM Baseline (`no_teacher_minilm`)** alongside `bge-large-en-v1.5` (335M), `e5-large-v2` (335M), and `online_cross_encoder_top15` (`results/metrics/q1_bankfaqs_baselines.csv`):
  - `no_teacher_minilm`: $0.649 \pm 0.002$ Acc@1 ($0.52$ ms/q GPU) — explicitly positioned as the supervised upper reference when ground-truth `(Question, Answer)` pairs are known.
  - `V8`/`V9` (no gold query--FAQ labels): $0.639$--$0.640$ Acc@1 ($0.53$--$0.55$ ms/q GPU), recovering **98.6%** of gold-pair supervised Acc@1 while beating $14.8\times$ larger zero-shot `bge-large-en-v1.5` ($0.584$) and `e5-large-v2` ($0.596$).

## Editor Critique 3: Clarify evaluation setup and check numerical inconsistencies
- **Verified & Added:**
  - `paper/UA-MACA_final_manuscript.tex` updated with exact CSV-backed numbers from `results/metrics/`.
  - Updated `Future work` and `Threats to validity` so they accurately reflect the newly completed adaptive-$\rho$ and Listwise-KL experiments.
