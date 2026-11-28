"""SuperAgent v2.0: AIDE-style autonomous code-gen, tree-search, and multi-paradigm ensembling."""
import hashlib
import json
import shutil
import time
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score

from .audit import ROOT, Journal, digest, source_manifest, write_json
from .planner import BudgetStop
from .runtime_utils import compute_metric, encode_labels, gpu_inventory, is_higher_better
from .v2_ingest import (
    build_canonical_splits,
    infer_fallback_task_spec,
    inspect_dev_dir,
    prepare_dev_workspace,
    prepare_test_staging,
    resolve_task_source,
)
from .v2_llm import AuditedLLMClient
from .v2_report import audit_v2, render_v2_report, seal_v2_run
from .v2_sandbox import check_code_safety, run_isolated_python, run_smoke_predict


INGEST_SYSTEM_PROMPT = """You are a senior ML engineer inspecting a previously unseen classification task directory (test files have been isolated and hidden).
Output TWO blocks:
1) A ```json ... ``` metadata block with:
{
  "task_spec": {
    "format": "csv"|"tsv"|"parquet"|"jsonl"|"npy"|"image_folder",
    "modality": "tabular"|"text"|"text_pair"|"image",
    "metric": "accuracy"|"balanced_accuracy"|"f1_macro"|"f1_weighted"|"f1_binary"|"roc_auc"|"log_loss",
    "features": [column names if table],
    "feature_names": [ordered column names from docs if npy tabular, else null],
    "target": target column name if table,
    "train_path": relative path if table,
    "val_path": relative path or null if table,
    "train_features_path": relative path if npy,
    "train_labels_path": relative path if npy,
    "val_features_path": relative path or null if npy,
    "val_labels_path": relative path or null if npy,
    "allow_pickle": true|false if npy,
    "train_dir": relative path if image_folder,
    "val_dir": relative path or null if image_folder,
    "image_col": column name containing image paths/filenames if table+images, else null,
    "image_dir": relative directory containing images if table+images, else null
  },
  "reason": one-sentence summary of detected task & metric
}
2) A raw ```python ... ``` block containing the EDA script that reads dev files from --dev-dir and writes JSON to --out-file summarizing class balance, missing patterns, ordinal/categorical/text/image statistics, and feature engineering ideas. Keep eda_report.json concise (< 4 KB, top-10 categories per column). Do NOT embed code inside JSON and do NOT reference test files."""

PLAN_SYSTEM_PROMPT = """You are a Grandmaster ML/DL architect designing a diverse research plan for a classification task.
Given the task_spec, eda_report, and hardware inventory (CPU/RAM/GPUs with live free VRAM and util_pct), propose a research plan of 4-5 GENUINELY DIVERSE model paradigms tailored to the modality, data size, and available VRAM.
CRITICAL SCHEDULING RULE: ALWAYS order `paradigms` from fast, high-ROI baselines (priority 1, <120s) to heavier deep models (priority 3-4) so verified OOF scores and cross-family diversity are locked in early within the time budget.
For tabular: parse ordinal/bucketed/time strings into dual numeric + categorical views, use strictly inner-KFold OOF smoothed target encoding (never leaky train-row target encoding), frequency/count encoding, and 2-way/3-way interactions across 5 diverse families ordered fast GBDTs first and PyTorch ResNet last:
  (1) CatBoost with native cat_features and automatic combinations (max_ctr_complexity=4),
  (2) LightGBM with native pandas Categorical dtype (NEVER drop/coerce original categoricals to NaN with pd.to_numeric!) + inner-OOF target encoding,
  (3) XGBoost (tree_method="hist", enable_categorical=True or dual views) + multi-seed fold bagging,
  (4) ExtraTrees / HistGradientBoosting / RandomForest with rich frequency + OOF-TE + ordinal features,
  (5) PyTorch Tabular ResNet/MLP with learned categorical embeddings + standardized numerics + cosine LR.
For text/text_pair: ALWAYS order fast-first across 4 genuinely diverse paradigms:
  (1) Priority 1 (fast CPU, <60s): shared-vocabulary antisymmetric TF-IDF (fit ONE word TfidfVectorizer(ngram_range=(1,3), min_df=2, max_features=80000, sublinear_tf=True) + ONE char_wb TfidfVectorizer(ngram_range=(3,5), min_df=2, max_features=80000, sublinear_tf=True) on list(A)+list(B) so vec(A) and vec(B) align column-by-column; stack [vec(A)-vec(B), |vec(A)-vec(B)|, vec(A)*vec(B)] + contrastive length/punctuation/overlap features into regularized LogisticRegression + calibrated LinearSVC + SGDClassifier, fitting each fold's models ONCE per fold),
  (2) Priority 2 (fast frozen GPU pass + CPU GBDT/linear, <120s): frozen strong pretrained sentence embeddings (e.g. BAAI/bge-base-en-v1.5 or sentence-transformers/all-mpnet-base-v2 extracted once in bf16 with no_grad then freed) combined via [eA-eB, |eA-eB|, eA*eB, cos_sim] + style/contrastive features with CatBoost/LightGBM/LogisticRegression,
  (3) Priority 3 (fine-tuned Transformer #1): inspect live GPU util_pct and free_mb — when GPUs are busy (util_pct >= 80%) or free_mb < 10000, prefer fast strong cross-encoders (e.g. microsoft/deberta-v3-small, max_length=96..128, 3-4 epochs, 1 seed/fold, pre-tokenized once + dynamic per-batch padding, bf16 autocast, saving the best-val-accuracy epoch checkpoint per fold) instead of slow multi-seed base models; when GPUs are idle (util_pct < 50% and free_mb >= 16000), microsoft/deberta-v3-base is preferred,
  (4) Priority 4 (fine-tuned Transformer #2): second distinct fine-tuned Transformer architecture (google/electra-base-discriminator, distilroberta-base, or distilbert-base-uncased with 3-4 epochs, 1 seed/fold, best-epoch checkpointing when GPUs are busy; or roberta-base when idle).
  For text_pair ALWAYS use deterministic 2x swap augmentation ((A,B)->y AND (B,A)->1-y) and symmetric TTA 0.5*(p(A,B)+1-p(B,A)).
For image: combine diverse paradigms — (1) fine-tuned modern pretrained timm CNN backbones (e.g. convnext_tiny.fb_in22k_ft_in1k, convnext_small.fb_in22k_ft_in1k, resnet34d), (2) fine-tuned Vision Transformer/Swin backbones (e.g. swin_tiny_patch4_window7_224, vit_small_patch16_224, eva02_tiny_patch14_224), and (3) frozen strong pretrained timm vision embeddings (extracted once label-free on GPU) + regularized LogisticRegression/LightGBM heads — with augmentations + horizontal-flip TTA.
When using CUDA, respect live free VRAM: use torch.amp.autocast("cuda", dtype=torch.bfloat16) (when supported, no GradScaler needed for bf16), gradient checkpointing for large backbones, small micro-batches with gradient accumulation, and torch.cuda.empty_cache() after each fold.
Never rely on dataset/task names. Return ONE JSON object:
{"summary": string, "paradigms": [{"family": string, "strategy": string, "priority": int}]}"""

SOLUTION_CONTRACT = """REQUIRED solution.py CLI CONTRACT:
1. Must support:
   python solution.py --mode train --dev-dir <dir> --out-dir <dir> --seed <int>
   python solution.py --mode predict --data-dir <dir> --artifacts-dir <dir> --out-dir <dir>
2. ALWAYS use the canonical data loaders from `superagent.runtime_utils`:
   - In `--mode train`: `X, y, folds, splits = load_dev_dataset(args.dev_dir)` (`X` is already concatenated train+val aligned to `y` and `folds`! For tabular/text or csv+images it is a `pd.DataFrame` where `splits["task_spec"]["image_col"]` holds resolved image paths; for `image_folder` `list[Path]`; for image/tabular npy arrays `np.ndarray` or `pd.DataFrame`).
   - In `--mode predict`: `X_test = load_predict_inputs(args.data_dir, task_spec)` returning the exact matching structure!
   - NEVER re-implement raw file loading or train/val concatenation yourself.
   - PATH RULE (CRITICAL): In `--mode train`, ALWAYS persist ALL fold models/preprocessors, `classes.json`, and `task_spec.json` (`splits["task_spec"]`) inside `Path(args.out_dir) / "model_artifacts"`. In `--mode predict`, `--artifacts-dir` ALREADY points directly to that `model_artifacts/` directory — load ALL saved fold models and `Path(args.artifacts_dir) / "task_spec.json"` / `"classes.json"` directly (NEVER append an extra `"model_artifacts"` subdirectory, and NEVER return zero/constant placeholder predictions!).
   - NO SILENT FALLBACK RULE: NEVER wrap core model training/inference in broad `try/except` that silently skips a primary/neural model and falls back to a weaker baseline; let real exceptions raise so autonomous debug recovery fixes them properly.
   - Perform ALL preprocessing, scaling, imputation, TF-IDF, target encoding, and feature engineering STRICTLY INSIDE EACH FOLD's training split! (Any target encoding on training rows MUST use inner StratifiedKFold OOF smoothing so training rows never encode their own targets.)
   - Compute out-of-fold probabilities `oof_probs` of shape `(len(y), len(classes))` float32 (columns aligned to `splits["classes"]`), and `oof_preds` of shape `(len(y),)` using original class labels from `splits["classes"]`.
   - Save in `--out-dir`:
     - `oof_probs.npy` (float32, allow_pickle=False)
     - `oof_preds.npy` (allow_pickle=False)
     - `metrics.json` (`{"cv_score": float, "fold_scores": [...], "classes": classes}`)
     - `model_artifacts/` containing saved fold models/preprocessors, `classes.json`, and `task_spec.json` (`splits["task_spec"]`).
   - PANDAS 3.0 DTYPE RULE (CRITICAL): In pandas 3+, string columns have `StringDtype` (`"str"`), NOT `object`! NEVER detect categorical/string columns with `dtype == object` — ALWAYS use `df.select_dtypes(include=["object", "string", "category"]).columns.tolist()` (or `not pd.api.types.is_numeric_dtype(df[c])`).
     - For CatBoost: cast EVERY `cat_features` column to plain Python `object` strings (`df[c] = df[c].fillna("__MISSING__").astype(str).astype(object)`) and pass `cat_features` explicitly to `Pool`/`fit` so no string value can ever be parsed as a numeric column.
     - For LightGBM / XGBoost: cast EVERY non-numeric column to pandas `category` (`df[c] = df[c].fillna("__MISSING__").astype(str).astype("category")`) aligned to fold-train categories.
   - Helper notes:
     - `pick_best_device()` returns a `str` (`"cuda:0"` or `"cpu"`): wrap with `torch.device(pick_best_device())` if accessing `.type`, prefer `bf16` autocast (no GradScaler needed for bf16), save `state_dict` only, and call `torch.cuda.empty_cache()` after each fold.
     - In `--mode predict`, call `superagent.runtime_utils.save_prediction_bundle(out_dir, preds, probs, classes)` and average predictions across ALL saved fold models."""

CODEGEN_SYSTEM_PROMPT = f"""You are an autonomous Kaggle Grandmaster writing complete, clean, leak-free Python code for `solution.py`.
{SOLUTION_CONTRACT}
CRITICAL DRAFT RULE:
- Implement ONLY ONE SINGLE DISTINCT MODEL FAMILY per `solution.py` (specifically the `assigned_paradigm` if provided). Do NOT build multi-family blends inside a draft node — Phase 4 handles multi-family ensembling!
- Keep `solution.py` focused, clean, and ~120-210 lines.
Modality best practices (apply strictly inside each CV fold):
- Tabular: build numeric + categorical dual views from ordinal/bucketed/time strings, inner-KFold OOF smoothed target encoding, frequency encoding, 2-way/3-way interaction features, and multi-seed fold bagging (2-3 seeds/fold). Keep original categorical columns as `pandas.Categorical` (for LightGBM/XGB) or explicit `astype(str).astype(object)` (for CatBoost) rather than coercing strings to NaN with `pd.to_numeric` or checking `dtype == object`.
- Text / Text-Pair:
  - Transformers: ALWAYS pre-tokenize once before training epochs (NEVER tokenize inside `__getitem__`) and use dynamic per-batch padding in `collate_fn` (NOT fixed `padding="max_length"`) for 3x faster GPU throughput; for text_pair use deterministic 2x swap augmentation (`list(A)+list(B)` with `y` and `1-y`), symmetric TTA, `max_length=96..128`, 3-5 epochs with 10% warmup + cosine decay, `bf16` autocast, 1 seed/fold initially (NEVER multi-seed inside a 5-fold Transformer draft when GPUs are busy `util_pct >= 80%`), ALWAYS evaluate fold-val accuracy after each epoch and save/restore the best-epoch checkpoint per fold, call `torch.cuda.empty_cache()`, and size the backbone (`deberta-v3-small`, `electra-base`, `distilbert`, vs `deberta-v3-base`) to finish all 5 folds comfortably within `< 65%` of `trial_seconds`.
  - TF-IDF text/text_pair: fit ONE shared word `TfidfVectorizer(ngram_range=(1,3), min_df=2, max_features=80000, sublinear_tf=True)` + ONE shared char_wb `TfidfVectorizer(ngram_range=(3,5), min_df=2, max_features=80000, sublinear_tf=True)` on `list(A)+list(B)` so `[vec(A)-vec(B), |vec(A)-vec(B)|, vec(A).multiply(vec(B))]` align properly, and fit each fold's linear models EXACTLY ONCE per fold (reuse the same fitted models to predict forward & swapped val and save them directly to `model_artifacts/` — NEVER refit the same fold models multiple times!).
- Image: handle `list[Path]` (`image_folder`), `pd.DataFrame` (`image_col`), or `np.ndarray` (`npy`) cleanly; load PIL RGB images and use strong pretrained `timm` CNN/ViT/Swin backbones (e.g. convnext_tiny.fb_in22k_ft_in1k, swin_tiny_patch4_window7_224, resnet34d) with RandomResizedCrop/HorizontalFlip/ColorJitter augmentations, cosine LR + warmup, label smoothing, bf16 mixed precision, `num_workers=4`, and horizontal-flip TTA; or frozen pretrained `timm` embeddings + LogisticRegression/LightGBM head. Budget epochs & batch size safely inside `trial_seconds`.
Output TWO blocks:
1) ```json
{{"reason": string, "hypothesis": string, "family": string}}
```
2) ```python
# complete executable solution.py (~120-210 lines, single model family, no placeholders/TODOs)
```
Do NOT embed code inside the JSON object."""

DEBUG_SYSTEM_PROMPT = f"""You are debugging a failed `solution.py` execution. Analyze the traceback/error, identify the root cause (API mismatch, dtype/NaN issue, `--artifacts-dir` path issue, CUDA OOM, shape mismatch, or predict smoke failure), and return fixed complete `solution.py` code.
If `smoke_predict_only` is true in the input payload AND existing `model_artifacts` files on disk are complete (meaning `--mode train` succeeded and ONLY `--mode predict` failed), fix the `--mode predict` logic and set `"skip_retrain": true` so training does not repeat needlessly.
{SOLUTION_CONTRACT}
Output TWO blocks:
1) ```json
{{"reason": string, "diagnosis": string, "skip_retrain": false}}
```
2) ```python
# complete fixed executable solution.py
```
Do NOT embed code inside the JSON object."""

SEARCH_DECIDE_SYSTEM_PROMPT = f"""You are guiding an AIDE-style tree search for a classification task.
Inspect the leaderboard (controller-verified OOF scores, orig_val subset scores, fold std, log_loss, error slices, and pairwise OOF complementarity), candidate codes, and remaining budget.
Choose ONE action:
- "improve": select an existing successful `parent_id` and propose a concrete targeted improvement (feature engineering, regularization, architecture, loss/class weighting, hyperparameters, TTA, etc.) with modified complete `solution.py` code.
- "draft": start a fresh paradigm from the research plan not yet tried (when diversity is needed).
- "stop": only allowed when >= 3 distinct successful model families and >= 6 valid trials exist and further tuning is unlikely to help.
{SOLUTION_CONTRACT}
Output TWO blocks (omit the python block only if action=="stop"):
1) ```json
{{"action": "improve"|"draft"|"stop", "parent_id": string_or_null, "family": string, "reason": string, "hypothesis": string}}
```
2) ```python
# complete executable solution.py
```
Do NOT embed code inside the JSON object."""

ENSEMBLE_SYSTEM_PROMPT = f"""You are designing a leakage-free multi-paradigm ensemble `solution.py` combining successful base nodes.
REQUIRED CLI CONTRACT:
- `--mode train --dev-dir <dir> --out-dir <dir> --seed <int>` (NOTE: `--data-dir` is NOT passed during `--mode train`; keep `--data-dir` and `--artifacts-dir` optional!)
- `--mode predict --data-dir <dir> --artifacts-dir <dir> --out-dir <dir>`
Each referenced member node `NID` has been staged at `model_artifacts/members/<NID>/` (containing `oof_probs.npy`, `solution.py`, and `model_artifacts/`).
In `--mode train`:
- Call `_, y, folds, splits = load_dev_dataset(args.dev_dir)` (`load_dev_dataset` ALREADY returns ALL dev rows = train+val concatenated so `len(y) == member oof_probs.shape[0]`; NEVER filter out `val` rows — run nested-OOF across all `len(y)` rows using `folds`!), and load `oof_probs.npy` from `Path(__file__).resolve().parent / "model_artifacts/members/<NID>/oof_probs.npy"` (or fallback `Path(args.out_dir) / "model_artifacts/members/<NID>/oof_probs.npy"`) for chosen members.
- CRITICAL: Fit ensemble weights / stacking meta-learner / log-odds (logit) blending / temperature calibration STRICTLY INSIDE EACH FOLD of `folds` (nested OOF!), save fold meta-models/weights plus `classes.json` and `task_spec.json` (`splits["task_spec"]`) into `Path(args.out_dir) / "model_artifacts"`, and output strictly out-of-fold `oof_probs.npy` and `oof_preds.npy`!
In `--mode predict`:
- Run each member's `Path(args.artifacts_dir) / "members/<NID>/solution.py" --mode predict --data-dir <data-dir> --artifacts-dir <artifacts-dir>/members/<NID>/model_artifacts --out-dir <tmp_member_out>` via subprocess (`sys.executable`), read each member's `probs.npy`, apply the saved fold meta-models/weights, and call `save_prediction_bundle(out_dir, preds, probs, classes)`.
Output TWO blocks:
1) ```json
{{"family": "ensemble", "member_ids": [list_of_member_node_ids], "reason": string, "hypothesis": string}}
```
2) ```python
# complete executable ensemble solution.py
```
Do NOT embed code inside the JSON object."""


def _compact_for_prompt(obj, max_chars: int = 7000):
    """Ensure large EDA/plan payloads stay compact in LLM prompts."""
    raw = json.dumps(obj, ensure_ascii=False)
    if len(raw) <= max_chars:
        return obj
    return {"_truncated": True, "_original_chars": len(raw), "preview": raw[:max_chars]}


def _fallback_eda_code() -> str:
    return (
        "import argparse, json\nfrom pathlib import Path\nimport numpy as np\n\n"
        "def main():\n"
        "    p = argparse.ArgumentParser()\n"
        "    p.add_argument('--dev-dir', required=True)\n"
        "    p.add_argument('--out-file', required=True)\n"
        "    a = p.parse_args()\n"
        "    dev = Path(a.dev_dir)\n"
        "    files = [str(x.relative_to(dev)) for x in sorted(dev.rglob('*')) if x.is_file()]\n"
        "    Path(a.out_file).write_text(json.dumps({'files_count': len(files), 'note': 'fallback eda'}, indent=2))\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )


def _compute_oof_diagnostics(oof_probs: np.ndarray, y_true: np.ndarray, src_splits: np.ndarray,
                             folds: np.ndarray, classes: list, metric: str, higher_better: bool,
                             existing_nodes: list, run_dir: Path) -> dict:
    """Controller-verified independent evaluation & pairwise complementarity from OOF probs."""
    oof_probs = np.asarray(oof_probs, dtype=np.float64)
    if oof_probs.ndim != 2 or oof_probs.shape != (len(y_true), len(classes)):
        raise ValueError(f"oof_probs shape mismatch: expected {(len(y_true), len(classes))}, got {oof_probs.shape}")
    if not np.isfinite(oof_probs).all():
        raise ValueError("oof_probs contains NaN or Inf")
    oof_probs = np.clip(oof_probs, 0.0, 1.0)
    row_sums = oof_probs.sum(axis=1, keepdims=True)
    if (row_sums <= 0).any():
        raise ValueError("oof_probs contains zero-sum row")
    oof_probs = oof_probs / row_sums

    pred_idx = np.argmax(oof_probs, axis=1)
    if len(set(pred_idx.tolist())) < 2:
        raise ValueError("Model predicted only a single constant class across all OOF rows")
    y_pred = np.asarray([classes[i] for i in pred_idx])
    y_idx, _ = encode_labels(y_true, classes=classes)

    cv_score = compute_metric(y_true, y_pred=y_pred, y_prob=oof_probs, metric=metric)
    ll = compute_metric(y_true, y_pred=y_pred, y_prob=oof_probs, metric="log_loss")
    bal_acc = compute_metric(y_true, y_pred=y_pred, y_prob=oof_probs, metric="balanced_accuracy")
    f1_m = compute_metric(y_true, y_pred=y_pred, y_prob=oof_probs, metric="f1_macro")

    fold_scores = []
    for f in sorted(set(folds.tolist())):
        mask = folds == f
        fold_scores.append(compute_metric(y_true[mask], y_pred=y_pred[mask], y_prob=oof_probs[mask], metric=metric))

    orig_val_score = None
    val_mask = src_splits == "val"
    if val_mask.any():
        orig_val_score = compute_metric(y_true[val_mask], y_pred=y_pred[val_mask], y_prob=oof_probs[val_mask], metric=metric)

    # Confidence calibration bins
    conf = oof_probs.max(axis=1)
    correct = (pred_idx == y_idx)
    bins = []
    for lo, hi in [(0.0, 0.6), (0.6, 0.8), (0.8, 1.0001)]:
        m = (conf >= lo) & (conf < hi)
        if m.any():
            bins.append({"range": [lo, min(hi, 1.0)], "rows": int(m.sum()), "acc": round(float(correct[m].mean()), 4)})

    # Pairwise complementarity against existing verified nodes
    comparison = {}
    for node in existing_nodes:
        if node.get("status") != "ok":
            continue
        other_path = run_dir / node["trial_dir"] / "oof_probs.npy"
        if not other_path.exists():
            continue
        op = np.load(other_path, allow_pickle=False)
        other_correct = (np.argmax(op, axis=1) == y_idx)
        fixed = int((~other_correct & correct).sum())
        introduced = int((other_correct & ~correct).sum())
        if oof_probs.size > 1 and np.std(oof_probs) > 1e-12 and np.std(op) > 1e-12:
            corr = float(np.corrcoef(oof_probs.ravel(), op.ravel())[0, 1])
            if not np.isfinite(corr):
                corr = 0.0
        else:
            corr = 0.0
        comparison[node["node_id"]] = {
            "fixed_errors": fixed,
            "introduced_errors": introduced,
            "net_gain_rows": fixed - introduced,
            "oof_prob_corr": round(corr, 4),
        }

    return {
        "cv_score": float(cv_score),
        "orig_val_score": float(orig_val_score) if orig_val_score is not None else None,
        "fold_scores": [round(s, 6) for s in fold_scores],
        "fold_std": float(np.std(fold_scores)),
        "log_loss": float(ll),
        "balanced_accuracy": float(bal_acc),
        "f1_macro": float(f1_m),
        "confusion_matrix": confusion_matrix(y_idx, pred_idx).tolist(),
        "confidence_bins": bins,
        "comparison": comparison,
        "oof_probs_verified": oof_probs.astype(np.float32),
        "oof_preds_verified": y_pred,
    }


def _score_key(node: dict, higher_better: bool):
    s = node["cv_score"]
    val = s if higher_better else -s
    return (val, -node.get("fold_std", 0.0), -node.get("log_loss", 0.0))


def _compact_leaderboard(nodes: list, higher_better: bool) -> list:
    ok = [n for n in nodes if n.get("status") == "ok"]
    ok_sorted = sorted(ok, key=lambda n: _score_key(n, higher_better), reverse=True)
    return [{
        "node_id": n["node_id"],
        "phase": n["phase"],
        "parent_id": n.get("parent_id"),
        "family": n["family"],
        "cv_score": round(n["cv_score"], 6),
        "orig_val_score": round(n["orig_val_score"], 6) if n.get("orig_val_score") is not None else None,
        "fold_std": round(n["fold_std"], 6),
        "log_loss": round(n["log_loss"], 6),
        "seconds": n.get("seconds"),
        "reason": n.get("reason", "")[:220],
        "comparison": n.get("comparison", {}),
    } for n in ok_sorted]


def _build_auto_ensemble_code(member_ids: list[str], metric: str) -> str:
    """Build deterministic nested-OOF multi-paradigm ensemble solution.py."""
    members_lit = json.dumps(member_ids)
    return f'''import argparse, json, pickle, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from superagent.runtime_utils import compute_metric, encode_labels, is_higher_better, load_dev_dataset, save_prediction_bundle

MEMBER_IDS = {members_lit}
METRIC = {json.dumps(metric)}


def _norm_probs(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def _apply_blend(prob_list: list[np.ndarray], w: np.ndarray, mode: str) -> np.ndarray:
    if mode == "logit":
        logp = np.zeros_like(prob_list[0], dtype=np.float64)
        for wi, p in zip(w, prob_list):
            if wi > 0:
                logp += wi * np.log(np.clip(p, 1e-6, 1.0))
        logp -= logp.max(axis=1, keepdims=True)
        return _norm_probs(np.exp(logp))
    blend = np.zeros_like(prob_list[0], dtype=np.float64)
    for wi, p in zip(w, prob_list):
        if wi > 0:
            blend += wi * p
    return _norm_probs(blend)


def _apply_thr(probs: np.ndarray, thr: float) -> np.ndarray:
    if probs.shape[1] != 2 or abs(float(thr) - 0.5) < 1e-6:
        return probs
    p1 = np.clip(probs[:, 1], 1e-6, 1.0 - 1e-6)
    logit_p1 = np.log(p1 / (1.0 - p1))
    logit_thr = float(np.log(float(thr) / (1.0 - float(thr))))
    adj_p1 = 1.0 / (1.0 + np.exp(-np.clip(logit_p1 - logit_thr, -30.0, 30.0)))
    return _norm_probs(np.stack([1.0 - adj_p1, adj_p1], axis=1))


def _score_pair(y_idx: np.ndarray, probs: np.ndarray, classes: list) -> tuple[float, float]:
    val = compute_metric(y_idx, y_prob=probs, metric=METRIC)
    primary = val if is_higher_better(METRIC) else -val
    ll = compute_metric(y_idx, y_prob=probs, metric="log_loss")
    return (round(primary, 9), -round(ll, 9))


def _fit_stacker(prob_list: list[np.ndarray], y_idx: np.ndarray, n_classes: int, c_val: float, seed: int):
    feats = np.hstack([np.log(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in prob_list])
    clf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
    clf.fit(feats, y_idx)
    return clf, n_classes


def _predict_stacker(clf, n_classes: int, prob_list: list[np.ndarray]) -> np.ndarray:
    feats = np.hstack([np.log(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in prob_list])
    raw = clf.predict_proba(feats)
    out = np.full((len(feats), n_classes), 1e-6, dtype=np.float64)
    for col_i, cls_id in enumerate(clf.classes_):
        out[:, int(cls_id)] = raw[:, col_i]
    return _norm_probs(out)


def _select_inner_strategy(member_probs: list[np.ndarray], y_idx: np.ndarray, classes: list, seed: int) -> dict:
    m = len(member_probs)
    n_cls = len(classes)
    _, counts = np.unique(y_idx, return_counts=True)
    n_splits = max(0, min(3, int(counts.min())))
    if n_splits < 2:
        w = np.ones(m, dtype=np.float64) / m
        return {{"type": "blend", "mode": "prob", "weights": w.tolist(), "thr": 0.5}}

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    inner_splits = list(skf.split(np.zeros(len(y_idx)), y_idx))

    best_key = (-1e18, -1e18)
    best_cfg = {{"type": "blend", "mode": "prob", "weights": (np.ones(m) / m).tolist(), "thr": 0.5}}
    best_inner_probs = _apply_blend(member_probs, np.ones(m, dtype=np.float64) / m, "prob")

    cand_weights = [np.eye(m)[i] for i in range(m)]
    cand_weights.append(np.ones(m, dtype=np.float64) / m)
    for i in range(m):
        for j in range(i + 1, m):
            for wi in (0.2, 0.35, 0.5, 0.65, 0.8):
                v = np.zeros(m, dtype=np.float64)
                v[i], v[j] = wi, 1.0 - wi
                cand_weights.append(v)

    for mode in ("prob", "logit"):
        best_mode_key = (-1e18, -1e18)
        best_mode_w = np.ones(m, dtype=np.float64) / m
        best_ll_key = (-1e18, -1e18)
        best_ll_w = np.ones(m, dtype=np.float64) / m
        for w in cand_weights:
            p_b = _apply_blend(member_probs, w, mode)
            k = _score_pair(y_idx, p_b, classes)
            if k > best_mode_key:
                best_mode_key, best_mode_w = k, w.copy()
            lk = (k[1], k[0])
            if lk > best_ll_key:
                best_ll_key, best_ll_w = lk, w.copy()
        for kind, init_w, start_k in (("metric", best_mode_w, best_mode_key), ("logloss", best_ll_w, best_ll_key)):
            w_curr = init_w.copy()
            curr_k = start_k
            for step in (0.1, 0.05, 0.02):
                improved = True
                while improved:
                    improved = False
                    for i in range(m):
                        for j in range(m):
                            if i == j or w_curr[j] < step - 1e-12:
                                continue
                            w_try = w_curr.copy()
                            w_try[i] += step
                            w_try[j] = max(0.0, w_try[j] - step)
                            w_try /= w_try.sum()
                            raw_k = _score_pair(y_idx, _apply_blend(member_probs, w_try, mode), classes)
                            cmp_k = raw_k if kind == "metric" else (raw_k[1], raw_k[0])
                            if cmp_k > curr_k:
                                curr_k, w_curr, improved = cmp_k, w_try, True
            p_cand = _apply_blend(member_probs, w_curr, mode)
            cand_key = _score_pair(y_idx, p_cand, classes)
            if cand_key > best_key:
                best_key = cand_key
                best_cfg = {{"type": "blend", "mode": mode, "weights": w_curr.tolist(), "thr": 0.5}}
                best_inner_probs = p_cand

    if len(np.unique(y_idx)) >= 2:
        for c_val in (0.1, 0.5, 1.0):
            oof_stack = np.zeros((len(y_idx), n_cls), dtype=np.float64)
            ok_inner = True
            for itr, iva in inner_splits:
                if len(np.unique(y_idx[itr])) < 2:
                    ok_inner = False
                    break
                clf, _ = _fit_stacker([p[itr] for p in member_probs], y_idx[itr], n_cls, c_val, seed)
                oof_stack[iva] = _predict_stacker(clf, n_cls, [p[iva] for p in member_probs])
            if ok_inner:
                oof_stack = _norm_probs(oof_stack)
                k = _score_pair(y_idx, oof_stack, classes)
                if k > best_key:
                    best_key = k
                    best_cfg = {{"type": "stack", "C": c_val, "thr": 0.5}}
                    best_inner_probs = oof_stack

    best_thr = 0.5
    if n_cls == 2 and METRIC in {{"accuracy", "balanced_accuracy", "f1_binary", "f1_macro", "f1_weighted"}}:
        base_score = compute_metric(y_idx, y_prob=best_inner_probs, metric=METRIC)
        best_thr_score = base_score
        for thr in np.linspace(0.40, 0.60, 41):
            p_adj = _apply_thr(best_inner_probs, float(thr))
            sc = compute_metric(y_idx, y_prob=p_adj, metric=METRIC)
            if sc > best_thr_score + 1e-9:
                best_thr_score = sc
                best_thr = float(thr)
        if best_thr_score < base_score + 0.001:
            best_thr = 0.5
    best_cfg["thr"] = best_thr
    return best_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "predict"])
    ap.add_argument("--dev-dir")
    ap.add_argument("--data-dir")
    ap.add_argument("--artifacts-dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=3102)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.mode == "train":
        _, y, folds, splits = load_dev_dataset(args.dev_dir)
        classes = splits["classes"]
        y_idx, _ = encode_labels(y, classes=classes)
        n_cls = len(classes)

        members_base = Path(__file__).resolve().parent / "model_artifacts" / "members"
        if not members_base.exists():
            members_base = out / "model_artifacts" / "members"
        member_probs = [_norm_probs(np.load(members_base / nid / "oof_probs.npy", allow_pickle=False)) for nid in MEMBER_IDS]

        oof_probs = np.zeros((len(y_idx), n_cls), dtype=np.float32)
        fold_scores = []
        fold_metas = {{}}
        for f in sorted(set(folds.tolist())):
            tr, va = folds != f, folds == f
            cfg = _select_inner_strategy([p[tr] for p in member_probs], y_idx[tr], classes, args.seed + int(f))
            thr = float(cfg.get("thr", 0.5))
            if cfg["type"] == "stack":
                clf, _ = _fit_stacker([p[tr] for p in member_probs], y_idx[tr], n_cls, cfg["C"], args.seed + int(f))
                pred_va = _apply_thr(_predict_stacker(clf, n_cls, [p[va] for p in member_probs]), thr)
                fold_metas[int(f)] = {{"type": "stack", "clf": clf, "n_classes": n_cls, "thr": thr}}
            else:
                w = np.asarray(cfg["weights"], dtype=np.float64)
                mode = cfg.get("mode", "prob")
                pred_va = _apply_thr(_apply_blend([p[va] for p in member_probs], w, mode), thr)
                fold_metas[int(f)] = {{"type": "blend", "mode": mode, "weights": w.tolist(), "thr": thr}}
            oof_probs[va] = pred_va.astype(np.float32)
            fold_scores.append(compute_metric(y_idx[va], y_prob=pred_va, metric=METRIC))

        active_ids = [
            nid for j, nid in enumerate(MEMBER_IDS)
            if any(m["type"] == "stack" or m["weights"][j] > 1e-6 for m in fold_metas.values())
        ] or [MEMBER_IDS[0]]

        art_dir = out / "model_artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        with (art_dir / "ensemble_meta.pkl").open("wb") as fh:
            pickle.dump({{"member_ids": MEMBER_IDS, "active_ids": active_ids, "fold_metas": fold_metas}}, fh)
        (art_dir / "classes.json").write_text(json.dumps(classes))
        (art_dir / "task_spec.json").write_text(json.dumps(splits["task_spec"]))

        oof_preds = np.asarray([classes[i] for i in np.argmax(oof_probs, axis=1)])
        np.save(out / "oof_probs.npy", oof_probs, allow_pickle=False)
        np.save(out / "oof_preds.npy", oof_preds, allow_pickle=False)
        cv_score = compute_metric(y_idx, y_prob=oof_probs, metric=METRIC)
        (out / "metrics.json").write_text(json.dumps({{"cv_score": float(cv_score), "fold_scores": fold_scores, "classes": classes}}))
    else:
        art_dir = Path(args.artifacts_dir)
        classes = json.loads((art_dir / "classes.json").read_text())
        meta = pickle.loads((art_dir / "ensemble_meta.pkl").read_bytes())
        member_ids = meta["member_ids"]
        active_set = set(meta["active_ids"])
        fold_metas = meta["fold_metas"]

        probs_by_id = {{}}
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for nid in member_ids:
                if nid not in active_set:
                    continue
                m_dir = art_dir / "members" / nid
                m_out = td_path / f"out_{{nid}}"
                m_out.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [
                        sys.executable,
                        str((m_dir / "solution.py").resolve()),
                        "--mode", "predict",
                        "--data-dir", str(Path(args.data_dir).resolve()),
                        "--artifacts-dir", str((m_dir / "model_artifacts").resolve()),
                        "--out-dir", str(m_out.resolve()),
                    ],
                    check=True,
                )
                probs_by_id[nid] = _norm_probs(np.load(m_out / "probs.npy", allow_pickle=False))

        sample_p = next(iter(probs_by_id.values()))
        full_probs_list = [probs_by_id.get(nid, np.full_like(sample_p, 1.0 / len(classes))) for nid in member_ids]
        fold_preds = []
        for fmeta in fold_metas.values():
            thr = float(fmeta.get("thr", 0.5))
            if fmeta["type"] == "stack":
                fold_preds.append(_apply_thr(_predict_stacker(fmeta["clf"], fmeta["n_classes"], full_probs_list), thr))
            else:
                w = np.asarray(fmeta["weights"], dtype=np.float64)
                mode = fmeta.get("mode", "prob")
                fold_preds.append(_apply_thr(_apply_blend(full_probs_list, w, mode), thr))
        final_probs = _norm_probs(np.mean(fold_preds, axis=0)).astype(np.float32)
        final_preds = np.asarray([classes[i] for i in np.argmax(final_probs, axis=1)])
        save_prediction_bundle(args.out_dir, final_preds, final_probs, classes)


if __name__ == "__main__":
    main()
'''


def _stage_ensemble_members(trial_dir: Path, member_ids: list, nodes_by_id: dict, run_dir: Path) -> None:
    members_root = trial_dir / "model_artifacts" / "members"
    if members_root.exists():
        shutil.rmtree(members_root)
    for mid in member_ids:
        if mid not in nodes_by_id or nodes_by_id[mid].get("status") != "ok":
            raise ValueError(f"Ensemble referenced unavailable node_id '{mid}'")
        src_dir = run_dir / nodes_by_id[mid]["trial_dir"]
        dst_dir = members_root / mid
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_dir / "solution.py", dst_dir / "solution.py")
        shutil.copy2(src_dir / "oof_probs.npy", dst_dir / "oof_probs.npy")
        shutil.copy2(src_dir / "oof_preds.npy", dst_dir / "oof_preds.npy")
        shutil.copytree(src_dir / "model_artifacts", dst_dir / "model_artifacts", dirs_exist_ok=True)


def _execute_and_debug_node(
    *,
    node_id: str,
    phase: str,
    parent_id: str | None,
    family: str,
    reason: str,
    hypothesis: str,
    initial_code: str,
    member_ids: list | None,
    nodes_by_id: dict,
    run_dir: Path,
    dev_dir: Path,
    smoke_dir: Path,
    splits_meta: dict,
    y_true: np.ndarray,
    src_splits: np.ndarray,
    folds: np.ndarray,
    task_dir: Path,
    llm: AuditedLLMClient,
    journal: Journal,
    settings: dict,
    remaining_fn,
    existing_nodes: list,
) -> dict:
    trial_dir = run_dir / f"node_{node_id}"
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True)

    code = initial_code
    debug_history = []
    max_dbg = int(settings.get("max_debug_retries", 3))
    metric = splits_meta["metric"]
    higher_better = is_higher_better(metric)
    classes = splits_meta["classes"]
    smoke_rows = int(splits_meta["smoke_expected_rows"])
    trained_artifacts_ready = False
    saved_diag = None
    saved_train_res = None
    skip_retrain_next = False
    predict_only_retries = 0

    for attempt in range(max_dbg + 1):
        safety_issues = check_code_safety(code, forbidden_paths=[str(task_dir)])
        if safety_issues:
            trained_artifacts_ready = False
            skip_retrain_next = False
            err_msg = "Safety guard blocked code: " + "; ".join(safety_issues)
            debug_history.append({"attempt": attempt, "stage": "safety", "error": err_msg})
            if attempt >= max_dbg or remaining_fn() < 30:
                return {
                    "node_id": node_id, "trial_dir": trial_dir.name, "phase": phase, "parent_id": parent_id,
                    "family": family, "reason": reason, "hypothesis": hypothesis, "status": "failed",
                    "error": err_msg, "debug_attempts": attempt, "debug_history": debug_history, "seconds": 0.0,
                }
            try:
                fix = llm.call_json(
                    DEBUG_SYSTEM_PROMPT,
                    {
                        "error": err_msg,
                        "failed_code": code,
                        "splits_meta": {k: v for k, v in splits_meta.items() if k != "image_records"},
                        "trial_seconds": int(settings["trial_seconds"]),
                    },
                    role_tag=f"debug_{node_id}_{attempt+1}",
                    code_key="code",
                    disable_thinking=True,
                )
                fixed_code = fix.get("code")
                if not isinstance(fixed_code, str) or not fixed_code.strip():
                    raise ValueError("Debug response omitted code")
                code = fixed_code
                continue
            except (BudgetStop, Exception) as exc:
                return {
                    "node_id": node_id, "trial_dir": trial_dir.name, "phase": phase, "parent_id": parent_id,
                    "family": family, "reason": reason, "hypothesis": hypothesis, "status": "failed",
                    "error": f"{err_msg}; debug failed: {exc}", "debug_attempts": attempt,
                    "debug_history": debug_history, "seconds": 0.0,
                }

        sol_py = trial_dir / "solution.py"
        sol_py.write_text(code)
        (trial_dir / "model_artifacts").mkdir(exist_ok=True)
        reusing_trained = bool(skip_retrain_next and trained_artifacts_ready and saved_diag is not None and (trial_dir / "oof_probs.npy").exists())
        skip_retrain_next = False

        if reusing_trained:
            train_res = saved_train_res
            diag = dict(saved_diag)
            err_msg = None
        else:
            if member_ids:
                try:
                    _stage_ensemble_members(trial_dir, member_ids, nodes_by_id, run_dir)
                except Exception as exc:
                    return {
                        "node_id": node_id, "trial_dir": trial_dir.name, "phase": phase, "parent_id": parent_id,
                        "family": family, "reason": reason, "hypothesis": hypothesis, "status": "failed",
                        "error": str(exc), "debug_attempts": attempt, "debug_history": debug_history, "seconds": 0.0,
                    }

            t_timeout = max(30, min(int(settings["trial_seconds"]), int(remaining_fn())))
            train_res = run_isolated_python(
                sol_py,
                ["--mode", "train", "--dev-dir", str(dev_dir.resolve()), "--out-dir", str(trial_dir.resolve()), "--seed", str(settings["seed"])],
                cwd=trial_dir,
                log_dir=trial_dir / f"logs_attempt_{attempt}",
                timeout_sec=t_timeout,
                threads=int(settings["threads"]),
            )

            err_msg = None
            if train_res["status"] != "ok":
                err_msg = f"Train {train_res['status']}: {train_res['error']}"
            elif not (trial_dir / "oof_probs.npy").exists():
                err_msg = "Train completed without writing oof_probs.npy"
            else:
                try:
                    oof_raw = np.load(trial_dir / "oof_probs.npy", allow_pickle=False)
                    diag = _compute_oof_diagnostics(
                        oof_raw, y_true, src_splits, folds, classes, metric, higher_better, existing_nodes, run_dir
                    )
                    trained_artifacts_ready = True
                    saved_train_res = train_res
                    saved_diag = diag
                except Exception as exc:
                    err_msg = f"OOF validation error: {exc}"
                    trained_artifacts_ready = False

        if err_msg is None:
            smoke_res = run_smoke_predict(
                sol_py,
                trial_dir / "model_artifacts",
                smoke_dir,
                trial_dir / f"smoke_out_{attempt}",
                expected_rows=smoke_rows,
                valid_classes=classes,
                timeout_sec=180,
                threads=int(settings["threads"]),
            )
            if not smoke_res["ok"]:
                err_msg = smoke_res["error"]

        if err_msg is None:
            # Persist verified OOF predictions cleanly.
            np.save(trial_dir / "oof_probs.npy", diag.pop("oof_probs_verified"), allow_pickle=False)
            np.save(trial_dir / "oof_preds.npy", diag.pop("oof_preds_verified"), allow_pickle=False)
            if member_ids:
                # Re-ensure members folder wasn't overwritten by user code
                _stage_ensemble_members(trial_dir, member_ids, nodes_by_id, run_dir)
            node = {
                "node_id": node_id,
                "trial_dir": trial_dir.name,
                "phase": phase,
                "parent_id": parent_id,
                "family": family,
                "reason": reason,
                "hypothesis": hypothesis,
                "member_ids": member_ids or [],
                "status": "ok",
                "cv_score": diag["cv_score"],
                "orig_val_score": diag["orig_val_score"],
                "fold_scores": diag["fold_scores"],
                "fold_std": diag["fold_std"],
                "log_loss": diag["log_loss"],
                "balanced_accuracy": diag["balanced_accuracy"],
                "f1_macro": diag["f1_macro"],
                "diagnostics": {
                    "confusion_matrix": diag["confusion_matrix"],
                    "confidence_bins": diag["confidence_bins"],
                },
                "comparison": diag["comparison"],
                "seconds": train_res["seconds"],
                "debug_attempts": attempt,
                "debug_history": debug_history,
                "solution_sha256": digest(sol_py),
            }
            journal.log("v2_node_succeeded", node_id=node_id, family=family, cv_score=node["cv_score"], attempt=attempt)
            return node

        debug_history.append({"attempt": attempt, "stage": "exec", "error": err_msg[-1500:]})
        journal.log("v2_node_attempt_failed", node_id=node_id, attempt=attempt, error=err_msg[-1000:])
        if attempt >= max_dbg or remaining_fn() < 45:
            return {
                "node_id": node_id, "trial_dir": trial_dir.name, "phase": phase, "parent_id": parent_id,
                "family": family, "reason": reason, "hypothesis": hypothesis, "status": "failed",
                "error": err_msg[-1800:], "debug_attempts": attempt, "debug_history": debug_history,
                "seconds": train_res.get("seconds", 0.0),
            }
        try:
            dbg_prompt = ENSEMBLE_SYSTEM_PROMPT if phase == "ensemble" else DEBUG_SYSTEM_PROMPT
            dbg_payload = {
                "error": err_msg[-2500:],
                "failed_code": code,
                "member_ids": member_ids if phase == "ensemble" else None,
                "splits_meta": {k: v for k, v in splits_meta.items() if k != "image_records"},
                "hardware": {"gpus": gpu_inventory()},
                "trial_seconds": int(settings["trial_seconds"]),
            }
            if trained_artifacts_ready:
                art_files = sorted(
                    str(p.relative_to(trial_dir / "model_artifacts"))
                    for p in (trial_dir / "model_artifacts").rglob("*") if p.is_file()
                )[:50]
                dbg_payload["smoke_predict_only"] = True
                dbg_payload["existing_artifact_files"] = art_files
            fix = llm.call_json(
                dbg_prompt,
                dbg_payload,
                role_tag=f"debug_{node_id}_{attempt+1}",
                code_key="code",
                disable_thinking=True,
            )
            fixed_code = fix.get("code")
            if not isinstance(fixed_code, str) or not fixed_code.strip():
                raise ValueError("Debug response omitted code")
            code = fixed_code
            if trained_artifacts_ready and fix.get("skip_retrain") is True and predict_only_retries < 2:
                skip_retrain_next = True
                predict_only_retries += 1
            else:
                skip_retrain_next = False
                trained_artifacts_ready = False
        except (BudgetStop, Exception) as exc:
            return {
                "node_id": node_id, "trial_dir": trial_dir.name, "phase": phase, "parent_id": parent_id,
                "family": family, "reason": reason, "hypothesis": hypothesis, "status": "failed",
                "error": f"{err_msg[-800:]}; debug halted: {exc}", "debug_attempts": attempt,
                "debug_history": debug_history, "seconds": train_res.get("seconds", 0.0),
            }


def run_solve(args) -> None:
    task_dir, contract = resolve_task_source(getattr(args, "task_dir", None), getattr(args, "task", None))
    out = Path(args.output).resolve()
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")
    out.mkdir(parents=True, exist_ok=False)

    journal = Journal(out / "events.jsonl")
    dev_dir, inputs_manifest = prepare_dev_workspace(task_dir, out)
    manifests = source_manifest()
    identity_payload = {"inputs": inputs_manifest, "metric_override": getattr(args, "metric", None)}
    identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()

    settings = {k: v for k, v in vars(args).items() if k != "func"}
    settings["task_dir"] = str(task_dir)
    if settings.get("provider"):
        settings["provider"] = str(Path(settings["provider"]).resolve())

    write_json(out / "source_manifest.json", manifests)
    write_json(out / "input_manifest.json", inputs_manifest)
    write_json(out / "run_options.json", settings)
    for rel in manifests:
        dst = out / "source_snapshot" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dst)

    provider_path = settings.get("provider") or str(ROOT / "configs/provider.v2_flash.json")
    provider_cfg = json.loads(Path(provider_path).read_text())
    shutil.copyfile(provider_path, out / "provider.json")

    ledger_path = ROOT / ".budget" / f"v2_{identity}.jsonl"
    llm = AuditedLLMClient(provider_cfg, journal, ledger_path, budget_limit_rmb=Decimal(str(args.budget_limit)))
    started = time.monotonic()

    def remaining() -> float:
        return float(args.time_budget) - (time.monotonic() - started)

    try:
        journal.log("v2_solve_started", task_dir=str(task_dir), inputs_sha256=identity, settings=settings)
        inspect_info = inspect_dev_dir(dev_dir, contract=contract)
        write_json(out / "inspect_dev.json", inspect_info)

        # Phase 1: Ingestion & EDA
        ingest_resp = llm.call_json(
            INGEST_SYSTEM_PROMPT,
            {"dev_inspection": inspect_info, "metric_override": getattr(args, "metric", None)},
            role_tag="ingest_eda",
            code_key="eda_code",
        )
        task_spec = ingest_resp.get("task_spec") or infer_fallback_task_spec(dev_dir, inspect_info, contract)
        if getattr(args, "metric", None):
            task_spec["metric"] = args.metric
        if contract and contract.get("target") and task_spec.get("format") in {"csv", "tsv", "parquet", "jsonl"}:
            task_spec["target"] = contract["target"]
            if contract.get("features"):
                task_spec["features"] = contract["features"]
        write_json(out / "task_spec.json", task_spec)

        splits_meta = build_canonical_splits(
            dev_dir, task_spec, out, n_folds=int(args.cv_folds), seed=int(args.seed)
        )
        write_json(out / "task_spec.json", splits_meta["task_spec"])
        y_true = np.load(dev_dir / splits_meta["targets_file"], allow_pickle=False)
        src_splits = np.load(dev_dir / splits_meta["source_splits_file"], allow_pickle=False)
        folds = np.load(dev_dir / splits_meta["folds_file"], allow_pickle=False)

        eda_code = ingest_resp.get("eda_code") or _fallback_eda_code()
        eda_report_path = out / "eda_report.json"
        eda_script = out / "eda.py"
        if not check_code_safety(eda_code, forbidden_paths=[str(task_dir)]):
            eda_script.write_text(eda_code)
            eda_res = run_isolated_python(
                eda_script,
                ["--dev-dir", str(dev_dir), "--out-file", str(eda_report_path)],
                cwd=out,
                log_dir=out / "eda_logs",
                timeout_sec=90,
                threads=int(args.threads),
            )
            if eda_res["status"] != "ok" or not eda_report_path.exists():
                eda_script.write_text(_fallback_eda_code())
                run_isolated_python(
                    eda_script,
                    ["--dev-dir", str(dev_dir), "--out-file", str(eda_report_path)],
                    cwd=out,
                    log_dir=out / "eda_logs_fallback",
                    timeout_sec=30,
                    threads=1,
                )
        else:
            eda_script.write_text(_fallback_eda_code())
            run_isolated_python(
                eda_script,
                ["--dev-dir", str(dev_dir), "--out-file", str(eda_report_path)],
                cwd=out,
                log_dir=out / "eda_logs_fallback",
                timeout_sec=30,
                threads=1,
            )
        eda_report = json.loads(eda_report_path.read_text()) if eda_report_path.exists() else {}

        compact_eda = _compact_for_prompt(eda_report, max_chars=7000)

        # Research plan
        research_plan = llm.call_json(
            PLAN_SYSTEM_PROMPT,
            {
                "splits_meta": {k: v for k, v in splits_meta.items() if k != "image_records"},
                "eda_report": compact_eda,
                "hardware": inspect_info["hardware"],
            },
            role_tag="research_plan",
        )
        write_json(out / "research_plan.json", research_plan)
        print(
            f"[v2] ingested format={splits_meta['format']} modality={splits_meta['modality']} "
            f"metric={splits_meta['metric']} n_dev={splits_meta['n_dev']} folds={splits_meta['n_folds']}",
            flush=True,
        )

        nodes = []
        nodes_by_id = {}
        higher_better = is_higher_better(splits_meta["metric"])
        smoke_dir = out / "val_smoke_data"
        budget_halted = False

        ensemble_reserve = (
            min(600.0, max(60.0, 0.15 * float(args.time_budget)))
            if int(args.ensemble_trials) > 0 and float(args.time_budget) > 180.0
            else 60.0
        )

        # Phase 2: Multi-Paradigm Drafting
        paradigms = sorted(
            research_plan.get("paradigms") or [],
            key=lambda p: p.get("priority", 99) if isinstance(p, dict) else 99,
        )
        draft_target = min(int(args.draft_count), int(args.max_trials))
        for d_idx in range(draft_target):
            has_ok = any(n.get("status") == "ok" for n in nodes)
            if remaining() < (ensemble_reserve if has_ok else 60):
                break
            node_id = f"{len(nodes):02d}"
            assigned = paradigms[d_idx] if d_idx < len(paradigms) else None
            settings_p2 = dict(settings)
            if remaining() > ensemble_reserve + 60:
                settings_p2["trial_seconds"] = max(
                    60,
                    min(int(settings["trial_seconds"]), int(remaining() - ensemble_reserve + 30)),
                )
            try:
                proposal = llm.call_json(
                    CODEGEN_SYSTEM_PROMPT,
                    {
                        "stage": "baseline" if d_idx == 0 else f"diverse_draft_{d_idx}",
                        "assigned_paradigm": assigned,
                        "research_plan": research_plan,
                        "splits_meta": {k: v for k, v in splits_meta.items() if k != "image_records"},
                        "eda_report": compact_eda,
                        "already_tried": [{"node_id": n["node_id"], "family": n["family"], "status": n["status"]} for n in nodes],
                        "hardware": {"gpus": gpu_inventory(), "threads": args.threads},
                        "trial_seconds": int(settings_p2["trial_seconds"]),
                    },
                    role_tag=f"draft_{node_id}",
                    code_key="code",
                    disable_thinking=True,
                )
            except BudgetStop as exc:
                budget_halted = True
                journal.log("v2_budget_halted", phase="draft", reason=str(exc))
                break
            except ValueError as exc:
                journal.log("v2_proposal_invalid", phase="draft", node_id=node_id, error=str(exc))
                continue

            draft_code = proposal.get("code")
            if not isinstance(draft_code, str) or not draft_code.strip():
                journal.log("v2_proposal_missing_code", phase="draft", node_id=node_id, proposal=proposal)
                continue

            node = _execute_and_debug_node(
                node_id=node_id,
                phase="draft",
                parent_id=None,
                family=proposal.get("family", f"draft_{d_idx}"),
                reason=proposal.get("reason", ""),
                hypothesis=proposal.get("hypothesis", ""),
                initial_code=draft_code,
                member_ids=None,
                nodes_by_id=nodes_by_id,
                run_dir=out,
                dev_dir=dev_dir,
                smoke_dir=smoke_dir,
                splits_meta=splits_meta,
                y_true=y_true,
                src_splits=src_splits,
                folds=folds,
                task_dir=task_dir,
                llm=llm,
                journal=journal,
                settings=settings_p2,
                remaining_fn=remaining,
                existing_nodes=nodes,
            )
            nodes.append(node)
            nodes_by_id[node_id] = node
            write_json(out / "experiments.json", nodes)
            print(
                f"[v2] node_{node_id} (draft/{node['family']}): status={node['status']} "
                f"cv={node.get('cv_score')} orig_val={node.get('orig_val_score')} "
                f"sec={node.get('seconds')} run_rmb={llm.run_spent}",
                flush=True,
            )

        # Phase 3: Diagnostic-Driven Iterative Refinement
        invalid_search_streak = 0
        while not budget_halted and len(nodes) < int(args.max_trials) and remaining() > ensemble_reserve:
            ok_nodes = [n for n in nodes if n.get("status") == "ok"]
            if not ok_nodes:
                break
            lb = _compact_leaderboard(nodes, higher_better)
            best_node = nodes_by_id[lb[0]["node_id"]]
            candidate_codes = {}
            seen_families = set()
            for entry in lb:
                nid = entry["node_id"]
                fam = entry["family"]
                if nid == best_node["node_id"] or (fam not in seen_families and len(candidate_codes) < 3):
                    limit = 24000 if nid == best_node["node_id"] else 16000
                    candidate_codes[nid] = (out / nodes_by_id[nid]["trial_dir"] / "solution.py").read_text()[:limit]
                    seen_families.add(fam)
            try:
                decision = llm.call_json(
                    SEARCH_DECIDE_SYSTEM_PROMPT,
                    {
                        "leaderboard": lb,
                        "best_node_id": best_node["node_id"],
                        "candidate_codes": candidate_codes,
                        "best_node_diagnostics": best_node.get("diagnostics"),
                        "research_plan": research_plan,
                        "splits_meta": {k: v for k, v in splits_meta.items() if k != "image_records"},
                        "remaining_trials": int(args.max_trials) - len(nodes),
                        "remaining_budget_rmb": str(llm.budget_limit - llm.spent),
                        "trial_seconds": int(settings["trial_seconds"]),
                    },
                    role_tag=f"search_{len(nodes):02d}",
                    code_key="code",
                )
            except BudgetStop as exc:
                budget_halted = True
                journal.log("v2_budget_halted", phase="improve", reason=str(exc))
                break
            except ValueError as exc:
                journal.log("v2_proposal_invalid", phase="improve", error=str(exc))
                invalid_search_streak += 1
                if invalid_search_streak >= 2:
                    break
                continue

            action = decision.get("action", "improve")
            distinct_families = {n["family"] for n in ok_nodes}
            if action == "stop" and len(distinct_families) >= 3 and len(ok_nodes) >= 6:
                journal.log("v2_search_stopped", reason=decision.get("reason", ""))
                break
            dec_code = decision.get("code")
            if not isinstance(dec_code, str) or not dec_code.strip():
                journal.log("v2_proposal_missing_code", phase="improve", decision=decision)
                invalid_search_streak += 1
                if invalid_search_streak >= 2:
                    break
                continue
            invalid_search_streak = 0

            parent_id = decision.get("parent_id") if action == "improve" else None
            if parent_id and parent_id not in nodes_by_id:
                parent_id = best_node["node_id"]
            node_id = f"{len(nodes):02d}"
            settings_p3 = dict(settings)
            if remaining() > ensemble_reserve + 60:
                settings_p3["trial_seconds"] = max(60, min(int(settings["trial_seconds"]), int(remaining() - ensemble_reserve + 30)))
            node = _execute_and_debug_node(
                node_id=node_id,
                phase=action if action in {"improve", "draft"} else "improve",
                parent_id=parent_id,
                family=decision.get("family", best_node["family"]),
                reason=decision.get("reason", ""),
                hypothesis=decision.get("hypothesis", ""),
                initial_code=dec_code,
                member_ids=None,
                nodes_by_id=nodes_by_id,
                run_dir=out,
                dev_dir=dev_dir,
                smoke_dir=smoke_dir,
                splits_meta=splits_meta,
                y_true=y_true,
                src_splits=src_splits,
                folds=folds,
                task_dir=task_dir,
                llm=llm,
                journal=journal,
                settings=settings_p3,
                remaining_fn=remaining,
                existing_nodes=nodes,
            )
            nodes.append(node)
            nodes_by_id[node_id] = node
            write_json(out / "experiments.json", nodes)
            print(
                f"[v2] node_{node_id} ({node['phase']}/{node['family']}): status={node['status']} "
                f"cv={node.get('cv_score')} orig_val={node.get('orig_val_score')} "
                f"sec={node.get('seconds')} run_rmb={llm.run_spent}",
                flush=True,
            )

        # Phase 4: Autonomous Multi-Paradigm Ensembling (deterministic nested-OOF + LLM custom ensemble)
        ok_base = [n for n in nodes if n.get("status") == "ok" and n.get("family") != "ensemble"]
        if int(args.ensemble_trials) > 0 and len(ok_base) >= 2:
            ranked_base = sorted(ok_base, key=lambda n: _score_key(n, higher_better), reverse=True)
            diverse_members = []
            seen_fams = set()
            for cand in ranked_base:
                if cand["family"] not in seen_fams:
                    diverse_members.append(cand["node_id"])
                    seen_fams.add(cand["family"])
                if len(diverse_members) >= 6:
                    break
            top_nid = ranked_base[0]["node_id"]
            top_fam = ranked_base[0]["family"]
            for cand in ranked_base[1:]:
                if len(diverse_members) >= 6:
                    break
                if cand["node_id"] not in diverse_members and cand["family"] == top_fam:
                    corr = cand.get("comparison", {}).get(top_nid, {}).get("oof_prob_corr", 1.0)
                    if corr < 0.985:
                        diverse_members.append(cand["node_id"])
                        break
            if len(diverse_members) < 2:
                diverse_members = [c["node_id"] for c in ranked_base[:2]]
            node_id = f"{len(nodes):02d}"
            auto_code = _build_auto_ensemble_code(diverse_members, splits_meta["metric"])
            auto_settings = dict(settings, trial_seconds=min(int(settings["trial_seconds"]), 300), max_debug_retries=0)
            auto_node = _execute_and_debug_node(
                node_id=node_id,
                phase="ensemble",
                parent_id=",".join(diverse_members),
                family="ensemble",
                reason="Deterministic nested-OOF multi-paradigm ensemble across top diverse base families",
                hypothesis="Combine diverse base families via strictly in-fold validated simplex blending / logit stacking",
                initial_code=auto_code,
                member_ids=diverse_members,
                nodes_by_id=nodes_by_id,
                run_dir=out,
                dev_dir=dev_dir,
                smoke_dir=smoke_dir,
                splits_meta=splits_meta,
                y_true=y_true,
                src_splits=src_splits,
                folds=folds,
                task_dir=task_dir,
                llm=llm,
                journal=journal,
                settings=auto_settings,
                remaining_fn=lambda: max(remaining(), 180.0),
                existing_nodes=nodes,
            )
            nodes.append(auto_node)
            nodes_by_id[node_id] = auto_node
            write_json(out / "experiments.json", nodes)
            print(
                f"[v2] node_{node_id} (auto_ensemble): status={auto_node['status']} "
                f"cv={auto_node.get('cv_score')} orig_val={auto_node.get('orig_val_score')} "
                f"sec={auto_node.get('seconds')} run_rmb={llm.run_spent}",
                flush=True,
            )

        for e_idx in range(int(args.ensemble_trials)):
            if budget_halted or len(ok_base) < 2 or remaining() < 60:
                break
            lb = _compact_leaderboard(nodes, higher_better)
            try:
                ens_dec = llm.call_json(
                    ENSEMBLE_SYSTEM_PROMPT,
                    {
                        "ensemble_round": e_idx + 1,
                        "leaderboard": lb,
                        "splits_meta": {k: v for k, v in splits_meta.items() if k != "image_records"},
                        "remaining_budget_rmb": str(llm.budget_limit - llm.spent),
                    },
                    role_tag=f"ensemble_{e_idx+1}",
                    code_key="code",
                )
            except BudgetStop as exc:
                budget_halted = True
                journal.log("v2_budget_halted", phase="ensemble", reason=str(exc))
                break
            except ValueError as exc:
                journal.log("v2_proposal_invalid", phase="ensemble", error=str(exc))
                continue

            ens_code = ens_dec.get("code")
            if not isinstance(ens_code, str) or not ens_code.strip():
                journal.log("v2_proposal_missing_code", phase="ensemble", decision=ens_dec)
                continue

            m_ids = ens_dec.get("member_ids") or [n["node_id"] for n in ok_base[:2]]
            node_id = f"{len(nodes):02d}"
            node = _execute_and_debug_node(
                node_id=node_id,
                phase="ensemble",
                parent_id=",".join(m_ids),
                family="ensemble",
                reason=ens_dec.get("reason", ""),
                hypothesis=ens_dec.get("hypothesis", ""),
                initial_code=ens_code,
                member_ids=m_ids,
                nodes_by_id=nodes_by_id,
                run_dir=out,
                dev_dir=dev_dir,
                smoke_dir=smoke_dir,
                splits_meta=splits_meta,
                y_true=y_true,
                src_splits=src_splits,
                folds=folds,
                task_dir=task_dir,
                llm=llm,
                journal=journal,
                settings=settings,
                remaining_fn=remaining,
                existing_nodes=nodes,
            )
            nodes.append(node)
            nodes_by_id[node_id] = node
            write_json(out / "experiments.json", nodes)
            print(
                f"[v2] node_{node_id} (ensemble): status={node['status']} "
                f"cv={node.get('cv_score')} orig_val={node.get('orig_val_score')} "
                f"sec={node.get('seconds')} run_rmb={llm.run_spent}",
                flush=True,
            )

        # Phase 5: Selection & Self-Contained Packaging
        ok_all = [n for n in nodes if n.get("status") == "ok"]
        if not ok_all:
            raise RuntimeError("No successful candidate node was produced")
        winner = max(ok_all, key=lambda n: _score_key(n, higher_better))
        print(f"[v2] selected winner=node_{winner['node_id']} ({winner['family']}) cv={winner['cv_score']:.6f}", flush=True)

        sol_dir = out / "solution"
        if sol_dir.exists():
            shutil.rmtree(sol_dir)
        sol_dir.mkdir(parents=True)
        winner_src = out / winner["trial_dir"]
        shutil.copy2(winner_src / "solution.py", sol_dir / "solution.py")
        shutil.copytree(winner_src / "model_artifacts", sol_dir / "model_artifacts")

        pkg_smoke = run_smoke_predict(
            sol_dir / "solution.py",
            sol_dir / "model_artifacts",
            smoke_dir,
            out / "solution_smoke_verify",
            expected_rows=int(splits_meta["smoke_expected_rows"]),
            valid_classes=splits_meta["classes"],
            timeout_sec=180,
            threads=int(args.threads),
        )
        if not pkg_smoke["ok"]:
            raise RuntimeError(f"Packaged solution failed standalone smoke test: {pkg_smoke['error']}")

        if source_manifest() != manifests:
            raise RuntimeError("Source files modified during autonomous run")

        tree_payload = {
            "winner_node_id": winner["node_id"],
            "metric": splits_meta["metric"],
            "nodes": [
                {
                    "node_id": n["node_id"],
                    "phase": n["phase"],
                    "parent_id": n.get("parent_id"),
                    "family": n["family"],
                    "status": n["status"],
                    "cv_score": n.get("cv_score"),
                    "orig_val_score": n.get("orig_val_score"),
                }
                for n in nodes
            ],
        }
        write_json(out / "tree.json", tree_payload)
        write_json(out / "experiments.json", nodes)

        from .accounting import ledger_totals, run_receipts_complete
        ledger_rows = [json.loads(line) for line in llm.ledger.path.read_text().splitlines() if line.strip()]
        event_rows = [json.loads(line) for line in journal.path.read_text().splitlines() if line.strip()]
        totals = ledger_totals(ledger_rows)
        receipts_ok = run_receipts_complete(event_rows, ledger_rows, journal.path, provider_cfg)
        eligible = receipts_ok and not budget_halted and not totals["pending"] and totals["spent"] <= Decimal("20")

        summary = {
            "engine": "v2_aide",
            "status": "awaiting_final_evaluation" if eligible else "accounting_unresolved",
            "planner": "llm",
            "task_dir": str(task_dir),
            "format": splits_meta["format"],
            "modality": splits_meta["modality"],
            "metric": splits_meta["metric"],
            "classes": splits_meta["classes"],
            "n_dev": splits_meta["n_dev"],
            "n_folds": splits_meta["n_folds"],
            "selected_node_id": winner["node_id"],
            "selected_family": winner["family"],
            "cv_score": winner["cv_score"],
            "orig_val_score": winner.get("orig_val_score"),
            "solution_py": "solution/solution.py",
            "solution_sha256": digest(sol_dir / "solution.py"),
            "test_evaluated": False,
            "llm_run_cost_rmb": str(llm.run_spent),
            "llm_cost_rmb_cumulative": str(llm.spent),
            "llm_unconfirmed_reserve_rmb": str(llm.unconfirmed_reserve),
            "llm_accounting_complete": not bool(llm.unconfirmed_reserve),
            "current_run_receipts_complete": receipts_ok,
            "planner_halted": budget_halted,
            "eligible_for_final_evaluation": eligible,
            "experiments": len(nodes),
            "elapsed_seconds": round(time.monotonic() - started, 2),
        }
        write_json(out / "summary.json", summary)
        journal.log("v2_solve_completed", **summary)
        render_v2_report(out)
        seal_v2_run(out)
        print(json.dumps(summary, indent=2))
    finally:
        llm.close()


def evaluate_v2(args) -> None:
    """One-shot evaluation of packaged solution/solution.py on feature-only staged test inputs."""
    run_dir = Path(args.run).resolve()
    summary = json.loads((run_dir / "summary.json").read_text())
    if not summary.get("eligible_for_final_evaluation"):
        raise ValueError("Run is not eligible for final evaluation")
    if source_manifest() != json.loads((run_dir / "source_manifest.json").read_text()):
        raise ValueError("Source code changed after autonomous run")
    audit = audit_v2(run_dir)
    if not audit["artifacts_valid"]:
        raise ValueError(f"Pre-evaluation audit failed: {audit['failures']}")

    task_dir, contract = resolve_task_source(getattr(args, "task_dir", None) or summary.get("task_dir"), getattr(args, "task", None))
    task_spec = json.loads((run_dir / "task_spec.json").read_text())

    with (run_dir / "FINAL_EVALUATION_STARTED").open("x") as f:
        f.write(summary["solution_sha256"] + "\n")
    shutil.copyfile(run_dir / "artifact_manifest.json", run_dir / "development_manifest.json")

    journal = Journal(run_dir / "events.jsonl")
    journal.log("v2_final_evaluation_started", solution_sha256=summary["solution_sha256"])

    staging_dir = run_dir / "_test_feature_staging"
    pred_out = run_dir / "_test_pred_out"
    try:
        staged, y_test, test_hashes = prepare_test_staging(task_dir, task_spec, staging_dir, contract=contract)
        res = run_isolated_python(
            run_dir / "solution" / "solution.py",
            [
                "--mode", "predict",
                "--data-dir", str(staged.resolve()),
                "--artifacts-dir", str((run_dir / "solution" / "model_artifacts").resolve()),
                "--out-dir", str(pred_out.resolve()),
            ],
            cwd=run_dir / "solution",
            log_dir=run_dir / "final_eval_logs",
            timeout_sec=600,
            threads=int(getattr(args, "threads", 4)),
        )
        if res["status"] != "ok":
            raise RuntimeError(f"Final prediction failed: {res['error']}")

        shutil.copy2(pred_out / "preds.csv", run_dir / "test_predictions.csv")
        shutil.copy2(pred_out / "preds.npy", run_dir / "test_predictions.npy")
        if (pred_out / "probs.npy").exists():
            shutil.copy2(pred_out / "probs.npy", run_dir / "test_probs.npy")
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        if pred_out.exists():
            shutil.rmtree(pred_out)

    preds = np.load(run_dir / "test_predictions.npy", allow_pickle=False)
    probs = np.load(run_dir / "test_probs.npy", allow_pickle=False) if (run_dir / "test_probs.npy").exists() else None
    metric = summary["metric"]
    test_metrics = {"rows": int(len(preds)), "metric": metric, "test_hashes": test_hashes}
    if y_test is not None:
        if len(y_test) != len(preds):
            raise ValueError(f"Test prediction count {len(preds)} != label count {len(y_test)}")
        primary_score = compute_metric(y_test, y_pred=preds, y_prob=probs, metric=metric)
        y_idx, _ = encode_labels(y_test, classes=summary["classes"])
        p_idx, _ = encode_labels(preds, classes=summary["classes"])
        test_metrics.update({
            "score": primary_score,
            "accuracy": float(accuracy_score(y_idx, p_idx)),
            "balanced_accuracy": float(balanced_accuracy_score(y_idx, p_idx)),
            "f1_macro": float(f1_score(y_idx, p_idx, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_idx, p_idx).tolist(),
        })
        summary["test_score"] = primary_score
        summary["test_accuracy"] = test_metrics["accuracy"]
    else:
        summary["test_score"] = None

    write_json(run_dir / "test_metrics.json", test_metrics)
    summary["status"] = "final_evaluated"
    summary["test_evaluated"] = True
    write_json(run_dir / "summary.json", summary)
    journal.log("v2_final_evaluation_finished", **test_metrics)
    render_v2_report(run_dir)
    seal_v2_run(run_dir)
    print(json.dumps(test_metrics, indent=2))


def predict_v2(args) -> None:
    """Standalone inference wrapper using packaged solution/solution.py."""
    import tempfile
    from .v2_ingest import IMAGE_EXTS, _copy_or_link

    run_dir = Path(args.run).resolve()
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    task_spec = json.loads((run_dir / "task_spec.json").read_text()) if (run_dir / "task_spec.json").exists() else {}

    def _run_pred(effective_data_dir: Path) -> None:
        res = run_isolated_python(
            run_dir / "solution" / "solution.py",
            [
                "--mode", "predict",
                "--data-dir", str(effective_data_dir),
                "--artifacts-dir", str((run_dir / "solution" / "model_artifacts").resolve()),
                "--out-dir", str(out_dir),
            ],
            cwd=run_dir / "solution",
            log_dir=out_dir / "predict_logs",
            timeout_sec=600,
            threads=int(getattr(args, "threads", 4)),
        )
        if res["status"] != "ok":
            raise RuntimeError(f"predict-v2 failed: {res['error']}")

    if task_spec.get("format") == "image_folder" and not (data_dir / "test_files.json").exists():
        with tempfile.TemporaryDirectory() as td:
            staged = Path(td)
            img_dir = staged / "test"
            img_dir.mkdir(parents=True, exist_ok=True)
            manifest_rows = []
            imgs = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
            for idx, img in enumerate(imgs):
                fname = f"{idx:06d}_{img.name}"
                _copy_or_link(img, img_dir / fname)
                manifest_rows.append({"row_index": idx, "rel_path": f"test/{fname}"})
            write_json(staged / "test_files.json", manifest_rows)
            _run_pred(staged)
    else:
        _run_pred(data_dir)
    print(f"Predictions written to {out_dir}")
