# SuperAgent v2.0 Autonomous Research Report

Final designated-test accuracy: 0.730817.

- Engine: `v2_aide` | Planner: `llm`
- Modality: `text_pair` | Format: `csv` | Primary metric: `accuracy`
- Selected node: `04` (ensemble)
- Selected CV (accuracy): `0.736825` (orig_val OOF: `0.7276595744680852`)
- This run LLM cost: RMB 0.504592 (13 calls, 57716 in / 48645 out tokens)
- Task cumulative budget: RMB 1.965748 / 20.0

## Search Tree & Experiment Leaderboard

| Node | Phase | Parent | Family | Status | CV Score | Orig Val | LogLoss | Seconds |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 00 | draft | root | antisymmetric TF-IDF linear stack | ok | 0.678931 | 0.684043 | 0.6020 | 66.0 |
| 01 | draft | root | frozen pretrained sentence embeddings + GBDT/linear heads | ok | 0.702413 | 0.738298 | 0.5816 | 383.5 |
| 02 | draft | root | TF-IDF SVD + handcrafted pairwise GBDT | ok | 0.688129 | 0.637234 | 0.5820 | 815.2 |
| 03 | draft | root | fine-tuned DeBERTa-v3-small cross-encoder | ok | 0.487285 | 0.491489 | 0.7355 | 9.3 |
| 04 | ensemble | 01,02,00,03 | ensemble | ok | 0.736825 | 0.727660 | 0.5123 | 7.6 |
| 05 | ensemble | 00,01,02,03 | ensemble | failed | — | — | — | 0.9 |

## Trial Hypotheses & Diagnostics

### 00 (antisymmetric TF-IDF linear stack · ok)
- **Reason:** GPUs are saturated (util 98-99%) and the priority-1 paradigm is a CPU antisymmetric TF-IDF linear stack that is fast (<60s), leak-free, and a strong anchor for later ensembling.
- **Hypothesis:** Shared-vocabulary word+char TF-IDF with antisymmetric pairwise blocks (vA-vB, |vA-vB|, vA*vB) plus contrastive style features trained with class-balanced linear models per fold will yield a solid accuracy baseline while respecting strict per-fold fitting and swap-symmetry augmentation.
- **Debug attempts:** 3

### 01 (frozen pretrained sentence embeddings + GBDT/linear heads · ok)
- **Reason:** Priority 2 is a CPU-friendly, GPU-light paradigm: one frozen encoder pass then GBDT/linear heads. GPUs are saturated (util 98-99%, ~7GB free), so we extract embeddings once in bf16 with a small-batch no-grad pass, free the model, and do all model fitting on CPU. Features [eA-eB, |eA-eB|, eA*eB, cos, ||eA-eB||] + contrastive style features give a non-linear embedding-space view complementary to the TF-IDF linear baseline already tried.
- **Hypothesis:** Frozen bge-base sentence embeddings with antisymmetric pair features and multi-seed CatBoost/LightGBM/LogReg heads will reach accuracy comparable to or better than the TF-IDF linear baseline, and provide a diverse embedding view for later ensembling.

### 02 (TF-IDF SVD + handcrafted pairwise GBDT · ok)
- **Reason:** Assigned paradigm is TF-IDF SVD + handcrafted pairwise GBDT, a CPU-only tree-ensemble family that is diverse from already-tried linear-sparse and embedding-views. GPUs are saturated (99% util, ~7GB free) so staying CPU is critical.
- **Hypothesis:** Reduced-rank TF-IDF SVD views (word + char) combined with contrastive style/overlap features and antisymmetric pairwise interactions provide a dense low-noise signal on which LightGBM/CatBoost can learn non-linear decision boundaries complementary to linear sparse and embedding models, improving ensemble accuracy.

### 03 (fine-tuned DeBERTa-v3-small cross-encoder · ok)
- **Reason:** Priority-4 distinct paradigm: a fine-tuned cross-encoder that models A/B jointly, which is architecturally different from the three CPU draft nodes (TF-IDF linear, frozen embeddings, TF-IDF SVD GBDT). GPUs are saturated with only ~7GB free per A40, so I use micro-batch 8 + grad accumulation 4, gradient checkpointing, bf16 autocast, max_length 128, pretokenize once with dynamic padding, swap augmentation and symmetric TTA. DeBERTa-v3-small keeps memory/epoch cost well within trial budget.
- **Hypothesis:** A cross-encoder that attends jointly over [CLS] A [SEP] B [SEP] learns pairwise contrastive cues (which of two similar headlines 'wins') that sparse and frozen-embedding models miss, and antisymmetric swap augmentation + TTA enforce the pairwise invariance, boosting accuracy over the ~0.5 baseline and adding ensemble diversity.
- **Debug attempts:** 1

### 04 (ensemble · ok)
- **Reason:** Deterministic nested-OOF multi-paradigm ensemble across top diverse base families
- **Hypothesis:** Combine diverse base families via strictly in-fold validated simplex blending / logit stacking

### 05 (ensemble · failed)
- **Reason:** Node 04's nested-OOF ensemble across 00-03 achieved the best CV (0.7368) with strong net error reductions vs each base; all four base families are diverse (linear TF-IDF, frozen embeddings+GBDT, TF-IDF SVD GBDT, DeBERTa cross-encoder). We rebuild the same leakage-free stack with per-fold fitting of a constrained non-negative logit blend + logistic meta-learner fallback so it generalizes and matches the leaderboard result.
- **Hypothesis:** Per-fold non-negative logit-weight blending (with simplex/ridge fallback) over diverse base OOF probabilities improves pairwise-accuracy over any single member while staying leakage-free via nested OOF.
- **Error:** `Smoke predict did not write preds.csv and preds.npy`


## LLM Call Ledger

| Call | Role | Input | Output | RMB |
| --- | --- | ---: | ---: | ---: |
| `ab59d684` | ingest_eda | 1754 | 4113 | 0.036412 |
| `71e430f7` | research_plan | 3181 | 3173 | 0.031746 |
| `d28aa6a3` | draft_00 | 5580 | 3101 | 0.035968 |
| `df2cab03` | debug_00_1 | 5413 | 3283 | 0.03709 |
| `2929043b` | debug_00_2 | 5079 | 2730 | 0.031998 |
| `9432f7fe` | debug_00_3 | 4586 | 2378 | 0.028196 |
| `b5b61b22` | debug_00_3_json_repair | 6323 | 2339 | 0.031358 |
| `37c74b54` | draft_01 | 5581 | 2527 | 0.031378 |
| `e332e63a` | draft_02 | 5551 | 2908 | 0.034366 |
| `a6315716` | draft_03 | 5633 | 3078 | 0.03589 |
| `31c79b7b` | debug_03_1 | 4890 | 1909 | 0.025052 |
| `cead0140` | ensemble_1 | 2085 | 12288 | 0.102474 |
| `e3b89dfd` | ensemble_1_fast_retry | 2060 | 4818 | 0.042664 |
