#!/usr/bin/env python3
"""Leakage-free multi-paradigm ensemble (logit-stacking) solution.

CLI:
  --mode train   --dev-dir <dir>  --out-dir <dir> --seed <int>
  --mode predict --data-dir <dir> --artifacts-dir <dir> --out-dir <dir>
"""
import argparse
import csv
import importlib
import json
import sys
import subprocess
import tempfile
from pathlib import Path

import numpy as np

MEMBER_IDS = ["00", "01", "02", "03", "04", "05", "06", "07"]
EPS = 1e-6
import os


# ---------------------------------------------------------------------------
# Helper resolution
# ---------------------------------------------------------------------------
def _resolve(attr):
    names = [
        "leakage_free_common", "common", "utils", "helpers",
        "data_utils", "pipeline_utils", "dataset_utils", "bundle_utils",
    ]
    for name in names:
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        if hasattr(mod, attr):
            return getattr(mod, attr)
    for base in (Path(__file__).resolve().parent, Path.cwd()):
        if base.exists() and str(base) not in sys.path:
            sys.path.insert(0, str(base))
    for name in names:
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        if hasattr(mod, attr):
            return getattr(mod, attr)
    return None


def _try_load_npy(path):
    try:
        p = Path(path)
        if p.exists():
            return np.load(p, allow_pickle=True)
    except Exception:
        return None
    return None


def load_dev_dataset(dev_dir):
    fn = _resolve("load_dev_dataset")
    if fn is not None:
        try:
            return fn(dev_dir)
        except Exception:
            pass

    dev = Path(dev_dir)
    if not dev.exists():
        raise FileNotFoundError(f"dev-dir not found: {dev}")

    y = _try_load_npy(dev / "canonical_targets.npy")
    if y is None:
        y = _try_load_npy(dev / "y.npy")
    if y is None:
        parts = []
        for cand in ("y_train.npy", "y_val.npy"):
            arr = _try_load_npy(dev / cand)
            if arr is not None:
                parts.append(np.asarray(arr).reshape(-1))
        if parts:
            y = np.concatenate(parts)
    if y is None:
        raise FileNotFoundError(f"no targets found under {dev}")
    y = np.asarray(y).reshape(-1)

    folds = _try_load_npy(dev / "canonical_folds.npy")
    if folds is None:
        for cand in ("folds.npy", "fold_ids.npy", "source_folds.npy"):
            folds = _try_load_npy(dev / cand)
            if folds is not None:
                break
    if folds is None:
        raise FileNotFoundError(f"no folds found under {dev}")
    folds = np.asarray(folds).reshape(-1)

    splits = {}
    for cand in ("splits.json", "split_meta.json", "splits_meta.json"):
        p = dev / cand
        if p.exists():
            try:
                with open(p) as fh:
                    splits = json.load(fh)
                break
            except Exception:
                pass
    ts_path = dev / "task_spec.json"
    if ts_path.exists():
        try:
            with open(ts_path) as fh:
                ts = json.load(fh)
            if isinstance(splits, dict):
                splits.setdefault("task_spec", ts)
        except Exception:
            pass
    if isinstance(splits, dict) and "classes" not in splits:
        uniq = sorted(int(v) for v in np.unique(y))
        splits["classes"] = uniq if uniq else [0, 1]

    return None, y, folds, splits


def save_prediction_bundle(out_dir, preds, probs, classes):
    fn = _resolve("save_prediction_bundle")
    if fn is not None:
        try:
            return fn(out_dir, preds, probs, classes)
        except Exception:
            pass

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = np.asarray(preds).reshape(-1)
    probs = np.asarray(probs)

    np.save(out_dir / "preds.npy", preds)
    np.save(out_dir / "probs.npy", probs)

    # preds.csv with required columns ['row_index', 'prediction']
    with open(out_dir / "preds.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["row_index", "prediction"])
        for i, p in enumerate(preds):
            if isinstance(p, (np.integer,)):
                p = int(p)
            elif isinstance(p, (np.floating,)):
                p = float(p)
            writer.writerow([int(i), p])

    probs_csv = out_dir / "probs.csv"
    try:
        probs_arr = np.asarray(probs)
        if probs_arr.ndim == 2:
            with open(probs_csv, "w", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["row_index"] + [f"prob_{j}" for j in range(probs_arr.shape[1])])
                for i in range(probs_arr.shape[0]):
                    writer.writerow([int(i)] + [float(v) for v in probs_arr[i]])
        else:
            with open(probs_csv, "w", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["row_index", "prob"])
                for i, v in enumerate(probs_arr.reshape(-1)):
                    writer.writerow([int(i), float(v)])
    except Exception:
        pass

    with open(out_dir / "classes.json", "w") as f:
        json.dump([int(c) if isinstance(c, (np.integer,)) else c for c in classes], f)


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------
def _to_pos_prob(arr):
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2:
        if a.shape[1] == 1:
            return a[:, 0]
        return a[:, 1]
    return a


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def _sigmoid(z):
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _fit_logreg(X, y, l2=1e-3, lr=0.5, iters=2000):
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    y = y.astype(np.float64)
    for _ in range(iters):
        p = _sigmoid(X @ w + b)
        gw = (X.T @ (p - y)) / n + l2 * w
        gb = float(np.mean(p - y))
        w -= lr * gw
        b -= lr * gb
    return w, b


# ---------------------------------------------------------------------------
# Path / meta helpers
# ---------------------------------------------------------------------------
def _member_oof_path(nid, out_dir):
    p1 = Path(__file__).resolve().parent / "model_artifacts" / "members" / nid / "oof_probs.npy"
    if p1.exists():
        return p1
    return Path(out_dir) / "model_artifacts" / "members" / nid / "oof_probs.npy"


def _extract_classes(splits):
    if isinstance(splits, dict):
        if "classes" in splits and splits["classes"] is not None:
            return list(splits["classes"])
        ts = splits.get("task_spec") or {}
        if "classes" in ts and ts["classes"] is not None:
            return list(ts["classes"])
    return [0, 1]


def _extract_task_spec(splits):
    if isinstance(splits, dict):
        return splits.get("task_spec") or splits
    return {}


# ---------------------------------------------------------------------------
# TRAIN
# ---------------------------------------------------------------------------
def train(args):
    np.random.seed(int(args.seed))
    out_dir = Path(args.out_dir)
    art_dir = out_dir / "model_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    _, y, folds, splits = load_dev_dataset(args.dev_dir)
    y = np.asarray(y).reshape(-1)
    folds = np.asarray(folds).reshape(-1)
    N = len(y)
    classes = _extract_classes(splits)
    task_spec = _extract_task_spec(splits)

    members = []
    member_prob_cols = []
    for nid in MEMBER_IDS:
        path = _member_oof_path(nid, out_dir)
        if path.exists():
            arr = np.load(path)
            pos = _to_pos_prob(arr)
            if pos.shape[0] != N:
                raise ValueError(
                    f"member {nid} oof length {pos.shape[0]} != dev rows {N}"
                )
            members.append(nid)
            member_prob_cols.append(np.clip(pos, EPS, 1.0 - EPS))
    if not members:
        raise RuntimeError("No member OOF probabilities found.")

    P = np.column_stack(member_prob_cols)
    L = _logit(P)

    oof_pos = np.full(N, 0.5, dtype=np.float64)
    fold_models = []
    uniq_folds = np.unique(folds)
    for f in uniq_folds:
        tr_mask = folds != f
        va_mask = folds == f
        if tr_mask.sum() == 0 or va_mask.sum() == 0:
            continue
        L_tr = L[tr_mask]
        y_tr = y[tr_mask]

        mean = L_tr.mean(axis=0)
        std = L_tr.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        Z_tr = (L_tr - mean) / std

        w, b = _fit_logreg(Z_tr, y_tr)

        Z_va = (L[va_mask] - mean) / std
        oof_pos[va_mask] = _sigmoid(Z_va @ w + b)

        fold_models.append({
            "fold": int(f) if isinstance(f, (int, np.integer)) else str(f),
            "mean": mean.tolist(),
            "std": std.tolist(),
            "w": w.tolist(),
            "b": float(b),
        })

    oof_probs = np.column_stack([1.0 - oof_pos, oof_pos])
    oof_preds = (oof_pos >= 0.5).astype(np.int64)
    np.save(out_dir / "oof_probs.npy", oof_probs)
    np.save(out_dir / "oof_preds.npy", oof_preds)

    meta = {"members": members, "fold_models": fold_models}
    with open(art_dir / "meta_folds.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    with open(art_dir / "classes.json", "w") as fh:
        json.dump([int(c) if isinstance(c, (np.integer,)) else c for c in classes], fh)
    with open(art_dir / "task_spec.json", "w") as fh:
        json.dump(task_spec, fh, indent=2, default=str)

    print(f"[ensemble] trained on {N} rows, members={members}, folds={len(fold_models)}")


# ---------------------------------------------------------------------------
# PREDICT
# ---------------------------------------------------------------------------
def _run_member(nid, data_dir, art_dir, tmp_root):
    sol = Path(art_dir) / "members" / nid / "solution.py"
    mart = Path(art_dir) / "members" / nid / "model_artifacts"
    out = Path(tmp_root) / nid
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(sol),
        "--mode", "predict",
        "--data-dir", str(data_dir),
        "--artifacts-dir", str(mart),
        "--out-dir", str(out),
    ]
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    subprocess.run(cmd, check=True)
    arr = np.load(out / "probs.npy")
    return _to_pos_prob(arr)


def predict(args):
    art_dir = Path(args.artifacts_dir)
    with open(art_dir / "meta_folds.json") as fh:
        meta = json.load(fh)
    members = meta["members"]
    fold_models = meta["fold_models"]
    with open(art_dir / "classes.json") as fh:
        classes = json.load(fh)

    tmp_root = tempfile.mkdtemp(prefix="ens_members_")
    cols = []
    n_test = None
    for nid in members:
        try:
            pos = _run_member(nid, args.data_dir, args.artifacts_dir, tmp_root)
        except Exception as exc:
            print(f"[ensemble] WARNING member {nid} failed ({exc}); neutral 0.5")
            pos = None
        if pos is None:
            if n_test is None:
                continue
            pos = np.full(n_test, 0.5)
        if n_test is None:
            n_test = len(pos)
        if len(pos) != n_test:
            raise ValueError(f"member {nid} returned {len(pos)} rows, expected {n_test}")
        cols.append(np.clip(pos, EPS, 1.0 - EPS))

    if n_test is None:
        raise RuntimeError("All members failed during predict.")
    if not cols:
        raise RuntimeError("No valid member predictions available.")

    P = np.column_stack(cols)
    L = _logit(P)

    ps = []
    for fm in fold_models:
        mean = np.asarray(fm["mean"], dtype=np.float64)
        std = np.asarray(fm["std"], dtype=np.float64)
        std = np.where(std < 1e-8, 1.0, std)
        w = np.asarray(fm["w"], dtype=np.float64)
        b = float(fm["b"])
        Z = (L - mean) / std
        ps.append(_sigmoid(Z @ w + b))

    prob_pos = np.mean(np.stack(ps, axis=0), axis=0)
    probs = np.column_stack([1.0 - prob_pos, prob_pos])
    idx = (prob_pos >= 0.5).astype(np.int64)
    preds = np.array([classes[i] if i < len(classes) else i for i in idx])

    save_prediction_bundle(args.out_dir, preds, probs, classes)
    print(f"[ensemble] predicted {n_test} rows with members={members}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Leakage-free multi-paradigm ensemble")
    ap.add_argument("--mode", required=True, choices=["train", "predict"])
    ap.add_argument("--dev-dir", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--artifacts-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mode == "train":
        if not args.dev_dir:
            raise SystemExit("--dev-dir is required in train mode")
        train(args)
    else:
        if not args.data_dir or not args.artifacts_dir:
            raise SystemExit("--data-dir and --artifacts-dir are required in predict mode")
        predict(args)


if __name__ == "__main__":
    main()