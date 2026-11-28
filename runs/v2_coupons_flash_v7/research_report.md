# SuperAgent v2.0 Autonomous Research Report

Final designated-test accuracy: 0.777690.

- Engine: `v2_aide` | Planner: `llm`
- Modality: `tabular` | Format: `npy` | Primary metric: `accuracy`
- Selected node: `09` (ensemble)
- Selected CV (accuracy): `0.763970` (orig_val OOF: `0.7620689655172413`)
- This run LLM cost: RMB 1.135948 (22 calls, 165498 in / 100619 out tokens)
- Task cumulative budget: RMB 6.768816 / 20.0

## Search Tree & Experiment Leaderboard

| Node | Phase | Parent | Family | Status | CV Score | Orig Val | LogLoss | Seconds |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 00 | draft | root | CatBoost | ok | 0.761802 | 0.760591 | 0.5040 | 31.0 |
| 01 | draft | root | LightGBM | ok | 0.751257 | 0.756650 | 0.5189 | 10.8 |
| 02 | draft | root | XGBoost | ok | 0.754903 | 0.760591 | 0.5107 | 17.3 |
| 03 | draft | root | ExtraTrees/HistGradientBoosting | ok | 0.744654 | 0.744335 | 0.5266 | 19.5 |
| 04 | draft | root | PyTorch Tabular ResNet/MLP | ok | 0.739233 | 0.743842 | 0.6196 | 30.5 |
| 05 | improve | 00 | CatBoost | ok | 0.759042 | 0.753695 | 0.4952 | 298.5 |
| 06 | improve | 00 | CatBoost | ok | 0.763773 | 0.755665 | 0.4930 | 319.0 |
| 07 | improve | 06 | CatBoost+XGBoost blend | ok | 0.763181 | 0.753695 | 0.4930 | 276.9 |
| 08 | ensemble | 06,07,02,01,03,04 | ensemble | ok | 0.763970 | 0.763547 | 0.4931 | 22.5 |
| 09 | ensemble | 00,01,02,03,04,05,06,07 | ensemble | ok | 0.763970 | 0.762069 | 0.4911 | 1.6 |

## Trial Hypotheses & Diagnostics

### 00 (CatBoost · ok)
- **Reason:** Tabular binary classification with mixed categorical/ordinal fields; CatBoost handles native categoricals well and gives a fast, strong accuracy baseline without leakage.
- **Hypothesis:** CatBoost with native categorical handling, engineered ordinal/time/expiration features, frequency encodings, and 2-way categorical interactions fit per fold will deliver strong accuracy on accept_coupon.

### 01 (LightGBM · ok)
- **Reason:** LightGBM provides diverse GBDT family from CatBoost baseline; native categorical dtype preserves raw string semantics while inner-OOF target encoding adds high-cardinality signal without leakage.
- **Hypothesis:** LightGBM with native pandas Categorical handling, ordinal ranks, frequency encodings, and inner-5-fold smoothed OOF target encoding for occupation/income/coupon×expiration/time×coupon will match or beat CatBoost baseline on accuracy.
- **Debug attempts:** 3

### 02 (XGBoost · ok)
- **Reason:** Diverse tree-based paradigm assigned is XGBoost; needs hist tree_method with native categorical support, inner-KFold OOF smoothed target encoding computed strictly on outer-train rows, ordinal/time/cyclic features, and multi-seed fold bagging. Threshold tuning on OOF for accuracy. Follows pandas 3.0 dtype rule via select_dtypes(include=['object','string','category']) and casts to pandas category aligned per fold.
- **Hypothesis:** XGBoost with enable_categorical plus carefully smoothed inner-OOF target encoding for high-cardinality fields (occupation, income, coupon×expiration, time×coupon, occupation×income) and multi-seed fold averaging will decorrelate from CatBoost/LightGBM errors and improve accuracy after OOF threshold tuning, while remaining within ~120s budget on 8 threads.
- **Debug attempts:** 1

### 03 (ExtraTrees/HistGradientBoosting · ok)
- **Reason:** Priority 4 non-boosting tree diversity; ExtraTrees + HistGradientBoosting on a fully numeric engineered matrix for decorrelation from CatBoost/LightGBM/XGBoost drafts. Truly single-family (both are scikit-learn tree ensembles).
- **Hypothesis:** ExtraTrees (randomized splits, high variance reduction) and HistGradientBoosting offer decorrelated errors vs prior GBDT drafts on this mixed tabular coupon-acceptance task; fold-averaged probabilities with threshold tuning should match or exceed ~0.72 accuracy and add ensemble diversity.
- **Debug attempts:** 2

### 04 (PyTorch Tabular ResNet/MLP · ok)
- **Reason:** Priority 5 draft: PyTorch tabular ResNet with categorical embeddings gives architectural diversity from existing GBDT/ExtraTrees families. Busy A40s (99% util, ~7GB free) demand small micro-batches with grad accumulation and single seed/fold.
- **Hypothesis:** Learned embeddings for high-cardinality fields (occupation, income, coupon×expiration interactions) plus a residual MLP over standardized numeric features will capture smooth non-linear interactions that tree models miss, adding decorrelated OOF probabilities.

### 05 (CatBoost · ok)
- **Reason:** CatBoost node 00 is clearly the strongest family (cv 0.7618, best log_loss 0.504) while all six other paradigms score lower and are highly correlated (0.91-0.93) with it, so blending won't beat it. Highest-ROI move is to strengthen this exact model rather than add a new paradigm. Targeted upgrades: multi-seed fold bagging (variance reduction given fold_std 0.0153), a lower learning rate with more iterations + longer early stopping, age ordinal parsing, and a few extra count/ordinal features.
- **Hypothesis:** Averaging 3 seeds per fold plus lower LR / more rounds and slightly richer ordinal+count features will reduce seed variance and improve OOF accuracy and log_loss beyond 0.7618 while remaining well within the time budget (~90s).

### 06 (CatBoost · ok)
- **Reason:** CatBoost node 00 is the clear leader (cv 0.7618, log_loss 0.504) and node 05 (deeper CatBoost, log_loss 0.495) shows lower log-loss is achievable but accuracy dipped, indicating seed/binning variance dominates. With 2 trials left and all other families well below (0.744-0.755) and highly correlated (0.91-0.93), the highest-ROI move is a stronger, more stable CatBoost: proper Logloss early stopping (node 00 used eval_metric=Accuracy, which stops too early/erratically), multi-seed bagging per fold to reduce variance, slightly deeper trees, richer interactions and time/temperature features, plus OOF threshold tuning.
- **Hypothesis:** Averaging 3 CatBoost seeds per fold with Logloss-based early stopping and richer 2-way categorical interactions will reduce fold variance and lift OOF accuracy above 0.7618 by capturing more stable decision boundaries without leakage.

### 07 (CatBoost+XGBoost blend · ok)
- **Reason:** Node 06 CatBoost (cv 0.7638) is the leader but only 0.5% above node 02 XGBoost while their OOF probability correlation is only ~0.93 with 37-79 net-row gains in both directions — a strong sign of complementary errors and room for a per-fold weighted probability blend. With one trial left, an intra-solution blend of the (proven) CatBoost feature view + multi-seed XGBoost is the highest-ROI, lowest-risk move: it reuses the exact winning feature engineering, keeps CatBoost 3-seed averaging, adds 2-seed XGBoost, and tunes both blend weight and decision threshold on OOF accuracy.
- **Hypothesis:** Averaging 3-seed CatBoost with 2-seed XGBoost on the same dual-view feature table (native CatBoost categoricals for one, train-fold category-aligned pandas Categoricals for the other) plus an OOF-tuned blend weight/threshold will fix more errors than it introduces, lifting OOF accuracy from ~0.764 toward ~0.768-0.772 at comparable fold variance and log-loss.

### 08 (ensemble · ok)
- **Reason:** Deterministic nested-OOF multi-paradigm ensemble across top diverse base families
- **Hypothesis:** Combine diverse base families via strictly in-fold validated simplex blending / logit stacking

### 09 (ensemble · ok)
- **Reason:** Pick one representative from every distinct paradigm (CatBoost 00/06, deeper CatBoost 05, CatBoost+XGBoost 07, XGBoost 02, LightGBM 01, ExtraTrees/HistGB 03, PyTorch ResNet 04). Their OOF probability correlations span 0.83-0.99 (04 is most decorrelated at ~0.84, 03/01/02 around 0.91-0.94), and node-08's comparison table shows each paradigm fixes hundreds of rows the others miss. A regularised logistic stack over logit-transformed member probabilities fit strictly inside each outer fold will down-weight the redundant CatBoost clones while extracting complementary signal from the NN and ET families.
- **Hypothesis:** Nested-OOF L2-regularised logistic stacking on logit(member probs) reliably beats any single member (best CV 0.7638) and the prior 6-member ensemble (0.76397) because (a) the non-GBDT nodes 03/04 add large decorrelated error mass (fixed-errors 790/554 vs introduced 539/358 in node-08), (b) including the best-calibrated CatBoost 05 (log-loss 0.4952) improves probability quality used by the meta-learner, and (c) per-fold scalers plus L2 shrinkage prevent the highly-correlated CatBoost seeds from dominating, keeping the blend leakage-free.
- **Debug attempts:** 3


## LLM Call Ledger

| Call | Role | Input | Output | RMB |
| --- | --- | ---: | ---: | ---: |
| `abf72412` | ingest_eda | 1906 | 7306 | 0.06226 |
| `2fa24d3f` | research_plan | 3552 | 2364 | 0.026016 |
| `0ab83097` | draft_00 | 5730 | 2834 | 0.034132 |
| `82c3d726` | draft_01 | 5701 | 3300 | 0.037802 |
| `b861ba5e` | debug_01_1 | 5947 | 4057 | 0.04435 |
| `16c7b0d6` | debug_01_2 | 6856 | 4421 | 0.04908 |
| `d699512b` | debug_01_2_json_repair | 8734 | 4031 | 0.049716 |
| `b10fb9e5` | debug_01_3 | 6875 | 4465 | 0.04947 |
| `728da5a2` | draft_02 | 5686 | 4403 | 0.046596 |
| `076593a5` | debug_02_1 | 6885 | 4540 | 0.05009 |
| `c894e608` | draft_03 | 5711 | 4710 | 0.049102 |
| `3fc03948` | debug_03_1 | 7607 | 5005 | 0.055254 |
| `9faa415b` | debug_03_2 | 7979 | 4968 | 0.055702 |
| `ca2f041e` | draft_04 | 5775 | 4071 | 0.044118 |
| `97a48cb5` | search_05 | 16833 | 4118 | 0.06661 |
| `6ea0fb14` | search_06 | 17189 | 3343 | 0.061122 |
| `3344aaaa` | search_07 | 17629 | 6991 | 0.091186 |
| `bb8540a9` | ensemble_1 | 3758 | 10401 | 0.090724 |
| `ebfbbcf3` | debug_09_1 | 4975 | 3960 | 0.04163 |
| `ae1e5b71` | debug_09_2 | 6270 | 3884 | 0.043612 |
| `de104a43` | debug_09_2_json_repair | 7956 | 3543 | 0.044256 |
| `57b02919` | debug_09_3 | 5944 | 3904 | 0.04312 |
