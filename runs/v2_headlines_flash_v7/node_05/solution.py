#!/usr/bin/env python3
"""Leakage-free multi-paradigm ensemble over members 00,01,02,03.

Train: nested-OOF stacking — for each fold in `folds`, fit a blend model on the
       members' OOF probabilities restricted to the OTHER folds, then apply to
       the held-out fold. Saved fold meta-models used at predict time (average).
Predict: run each member's solution.py in predict mode, load probs.npy, apply
       saved per-fold meta-models, average, and save a prediction bundle.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

MEMBER_IDS = ["00", "01", "02", "03"]


# ---------------------------------------------------------------------------
# Local dataset loading (mirrors the harness contract)
# ---------------------------------------------------------------------------
def load_dev_dataset(dev_dir):
    """Return (X, y, folds, splits). Mirrors harness signature exactly."""
    dev_dir = Path(dev_dir)
    y = np.load(dev_dir / "canonical_targets.npy")
    folds = np.load(dev_dir / "canonical_folds.npy")
    try:
        source_splits = np.load(dev_dir / "canonical_source_splits.npy", allow_pickle=True)
    except Exception:
        source_splits = None
    meta_path = dev_dir / "splits_meta.json"
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            meta = {}
    splits = {"task_spec": meta.get("task_spec", {"modality": "text_pair", "metric": "accuracy"}),
              "source_splits": source_splits,
              "meta": meta}
    # X not actually used by the ensemble; return dev_dir path marker
    return dev_dir, y, folds, splits


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _sigmoid(z):
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


def _load_member_oof(here, out_dir, nid, n_expected):
    cands = [
        here / "model_artifacts" / "members" / nid / "oof_probs.npy",
        Path(out_dir) / "model_artifacts" / "members" / nid / "oof_probs.npy",
    ]
    for c in cands:
        if c.exists():
            arr = np.load(c)
            arr = np.asarray(arr, dtype=np.float64).reshape(-1)
            if arr.shape[0] == n_expected:
                return arr
            # try 2-col form
            raw = np.load(c)
            if raw.ndim == 2 and raw.shape[0] == n_expected and raw.shape[1] == 2:
                return raw[:, 1].astype(np.float64)
            raise ValueError(f"member {nid} oof shape {arr.shape} != {n_expected}")
    raise FileNotFoundError(f"missing oof_probs.npy for member {nid}: tried {cands}")


def _fit_blend(logits_mat, y, seed=0):
    """Fit non-negative logit weights + bias minimizing log-loss on given rows.

    logits_mat: (N, M) member logits. Returns dict params.
    Uses projected coordinate descent (simple and deterministic).
    """
    rng = np.random.RandomState(seed)
    N, M = logits_mat.shape
    y = y.astype(np.float64)

    # initialize with uniform weights
    w = np.full(M, 1.0 / M, dtype=np.float64)
    b = 0.0

    def loss(w_, b_):
        z = logits_mat @ w_ + b_
        # stable binary log-loss
        # loss = mean(log(1+exp(z)) - y*z)
        # use logaddexp
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    best_w, best_b, best_loss = w.copy(), b, loss(w, b)

    step = 0.25
    n_iter = 200
    for it in range(n_iter):
        lr = step / (1.0 + it / 40.0)
        # gradient wrt w
        z = logits_mat @ w + b
        p = _sigmoid(z)
        resid = (p - y)
        grad_w = logits_mat.T @ resid / N
        grad_b = float(np.mean(resid))

        # try a few perturbed candidate step sizes, pick best improvement
        improved = False
        for scale in (lr, lr * 0.5, lr * 0.1):
            w_new = np.clip(w - scale * grad_w, 0.0, None)
            # renormalize so sum(w) doesn't collapse to 0
            s = w_new.sum()
            if s < 1e-8:
                w_new = np.full(M, 1.0 / M)
            b_new = b - scale * grad_b
            l_new = loss(w_new, b_new)
            if l_new < best_loss - 1e-12:
                best_w, best_b, best_loss = w_new.copy(), b_new, l_new
                w, b = w_new, b_new
                improved = True
                break
        if not improved:
            # shrink step; break if tiny
            step *= 0.5
            if step < 1e-4:
                break

    # L2-regularized logistic regression fallback via closed-form-ish GD on
    # simplex-ish weights; keep the better of the two on the fitting rows.
    w2 = best_w.copy()
    b2 = best_b
    # small ridge refinement
    lam = 1e-3
    for it in range(300):
        z = logits_mat @ w2 + b2
        p = _sigmoid(z)
        resid = p - y
        grad_w = logits_mat.T @ resid / N + lam * w2
        grad_b = float(np.mean(resid))
        lr = 0.5 / (1.0 + it / 50.0)
        w2 = np.clip(w2 - lr * grad_w, 0.0, None)
        b2 = b2 - lr * grad_b
    if loss(w2, b2) < best_loss:
        best_w, best_b = w2, b2

    # normalize weights sum (keep scale meaningful for calibration)
    s = best_w.sum()
    if s > 1e-8:
        best_w = best_w / s * min(1.0, s) if s > 0 else best_w
    return {"w": best_w.tolist(), "b": float(best_b),
            "member_ids": MEMBER_IDS}


def _apply_blend(params, logits_mat):
    w = np.asarray(params["w"], dtype=np.float64)
    b = float(params["b"])
    z = logits_mat @ w + b
    return _sigmoid(z)


def save_prediction_bundle(out_dir, preds, probs, classes):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "preds.npy", np.asarray(preds))
    np.save(out_dir / "probs.npy", np.asarray(probs))
    (out_dir / "classes.json").write_text(json.dumps(list(classes)))
    # also emit predictions.csv for convenience
    try:
        import csv
        with open(out_dir / "predictions.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["label_pairwise"])
            for p in np.asarray(preds).tolist():
                wr.writerow([int(p)])
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
def cmd_train(args):
    here = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    artifacts_dir = out_dir / "model_artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    _, y, folds, splits = load_dev_dataset(args.dev_dir)
    y = np.asarray(y).astype(np.int64).reshape(-1)
    folds = np.asarray(folds).reshape(-1)
    N = y.shape[0]
    assert folds.shape[0] == N, f"folds {folds.shape} vs y {y.shape}"

    # Load member OOF probs (shape N)
    oof = {}
    for nid in MEMBER_IDS:
        oof[nid] = _load_member_oof(here, out_dir, nid, N)

    # Build member logits matrix (N, M)
    logits_mat = np.stack([_logit(oof[nid]) for nid in MEMBER_IDS], axis=1)

    classes = sorted(np.unique(y).tolist())
    np.save(artifacts_dir / "classes.npy", np.asarray(classes))
    (artifacts_dir / "classes.json").write_text(json.dumps(classes))
    task_spec = splits.get("task_spec", {})
    (artifacts_dir / "task_spec.json").write_text(json.dumps(task_spec))
    (artifacts_dir / "member_ids.json").write_text(json.dumps(MEMBER_IDS))

    # Nested OOF: for each fold, fit on other folds, apply on this fold.
    fold_params = []
    oof_pred_probs = np.zeros(N, dtype=np.float64)

    unique_folds = np.unique(folds)
    for f in unique_folds:
        val_mask = folds == f
        tr_mask = ~val_mask
        if tr_mask.sum() < 2 or val_mask.sum() == 0:
            # degenerate: fall back to uniform blend
            params = {"w": [1.0 / len(MEMBER_IDS)] * len(MEMBER_IDS),
                      "b": 0.0, "member_ids": MEMBER_IDS}
        else:
            params = _fit_blend(logits_mat[tr_mask], y[tr_mask], seed=int(args.seed) + int(f))
        probs_f = _apply_blend(params, logits_mat[val_mask])
        oof_pred_probs[val_mask] = probs_f
        fold_params.append({"fold": int(f), "params": params})

    # Save fold meta-models
    (artifacts_dir / "fold_meta_models.json").write_text(json.dumps(fold_params))
    # A simple mean of fold params for convenience / robustness
    W = np.array([fp["params"]["w"] for fp in fold_params], dtype=np.float64)
    B = np.array([fp["params"]["b"] for fp in fold_params], dtype=np.float64)
    (artifacts_dir / "blend_avg.json").write_text(json.dumps({
        "w": W.mean(axis=0).tolist(),
        "b": float(B.mean()),
        "member_ids": MEMBER_IDS,
    }))

    # OOF outputs
    oof_probs = np.zeros((N, 2), dtype=np.float64)
    oof_probs[:, 0] = 1.0 - oof_pred_probs
    oof_probs[:, 1] = oof_pred_probs
    # class order per classes
    cls_index = {c: i for i, c in enumerate(classes)}
    # reorder columns if classes != [0,1] (they are [0,1] here)
    if classes != [0, 1]:
        reordered = np.zeros_like(oof_probs)
        for c, i in cls_index.items():
            reordered[:, i] = oof_probs[:, 1] if c == 1 else oof_probs[:, 0]
        oof_probs = reordered

    oof_preds = np.argmax(oof_probs, axis=1)
    np.save(artifacts_dir / "oof_probs.npy", oof_probs)
    np.save(artifacts_dir / "oof_preds.npy", oof_preds)

    # Also copy to out_dir root for convenience
    np.save(out_dir / "oof_probs.npy", oof_probs)
    np.save(out_dir / "oof_preds.npy", oof_preds)

    acc = float(np.mean(oof_preds == y))
    print(f"[train] nested-OOF accuracy={acc:.6f}  n={N}  folds={len(fold_params)}")


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
def _resolve_member_solution(artifacts_dir, nid):
    base = Path(artifacts_dir) / "members" / nid
    sol = base / "solution.py"
    if not sol.exists():
        # staged location
        here = Path(__file__).resolve().parent
        alt = here / "model_artifacts" / "members" / nid / "solution.py"
        if alt.exists():
            sol = alt
    return sol


def _resolve_member_artifacts(artifacts_dir, nid):
    base = Path(artifacts_dir) / "members" / nid / "model_artifacts"
    if base.exists():
        return base
    here = Path(__file__).resolve().parent
    alt = here / "model_artifacts" / "members" / nid / "model_artifacts"
    return alt


def cmd_predict(args):
    here = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir)
    artifacts_dir = Path(args.artifacts_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    classes_path = artifacts_dir / "classes.json"
    if not classes_path.exists():
        classes_path = here / "model_artifacts" / "classes.json"
    classes = json.loads(classes_path.read_text())

    member_ids_path = artifacts_dir / "member_ids.json"
    if not member_ids_path.exists():
        member_ids_path = here / "model_artifacts" / "member_ids.json"
    member_ids = json.loads(member_ids_path.read_text()) if member_ids_path.exists() else MEMBER_IDS

    fold_meta_path = artifacts_dir / "fold_meta_models.json"
    if not fold_meta_path.exists():
        fold_meta_path = here / "model_artifacts" / "fold_meta_models.json"
    fold_meta = json.loads(fold_meta_path.read_text())

    # Run each member's predict in a temp dir
    member_probs = {}
    with tempfile.TemporaryDirectory() as tmp_root:
        tmp_root = Path(tmp_root)
        for nid in member_ids:
            member_sol = _resolve_member_solution(artifacts_dir, nid)
            member_art = _resolve_member_artifacts(artifacts_dir, nid)
            if not member_sol.exists():
                raise FileNotFoundError(f"member {nid} solution.py not found")
            m_out = tmp_root / nid
            m_out.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable, str(member_sol),
                "--mode", "predict",
                "--data-dir", str(data_dir),
                "--artifacts-dir", str(member_art),
                "--out-dir", str(m_out),
            ]
            print(f"[predict] running member {nid}: {' '.join(cmd)}")
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"[predict] member {nid} STDERR:\n{res.stderr}")
                raise RuntimeError(f"member {nid} predict failed rc={res.returncode}")
            probs_path = m_out / "probs.npy"
            if not probs_path.exists():
                raise FileNotFoundError(f"member {nid} did not write probs.npy in {m_out}")
            raw = np.load(probs_path)
            raw = np.asarray(raw, dtype=np.float64)
            if raw.ndim == 2 and raw.shape[1] == len(classes):
                # reorder to classes order
                cls_index = {int(c): i for i, c in enumerate(classes)}
                # assume raw columns are in member's own classes order == classes
                if raw.shape[1] == 2:
                    p1 = raw[:, 1]
                else:
                    p1 = raw[:, cls_index.get(1, 1)]
            elif raw.ndim == 2 and raw.shape[1] == 2:
                p1 = raw[:, 1]
            else:
                raise ValueError(f"member {nid} probs shape unexpected: {raw.shape}")
            member_probs[nid] = np.clip(p1, 1e-6, 1.0 - 1e-6)

    # Align member lengths
    lengths = {nid: p.shape[0] for nid, p in member_probs.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"member predict lengths mismatch: {lengths}")
    M = len(member_ids)
    logits_mat = np.stack([_logit(member_probs[nid]) for nid in member_ids], axis=1)

    # Average fold-meta predictions
    pred_probs_list = []
    for fm in fold_meta:
        params = fm["params"]
        # In case saved member_ids order differs, reorder params' w
        saved_ids = params.get("member_ids", member_ids)
        if saved_ids != member_ids:
            w_map = dict(zip(saved_ids, params["w"]))
            w = np.array([w_map.get(nid, 0.0) for nid in member_ids], dtype=np.float64)
        else:
            w = np.asarray(params["w"], dtype=np.float64)
        b = float(params["b"])
        z = logits_mat @ w + b
        pred_probs_list.append(_sigmoid(z))
    if not pred_probs_list:
        # fallback: average member probabilities
        avg = np.mean(np.stack([member_probs[nid] for nid in member_ids], axis=1), axis=1)
        p1 = avg
    else:
        p1 = np.mean(np.stack(pred_probs_list, axis=0), axis=0)

    p1 = np.clip(p1, 1e-6, 1.0 - 1e-6)
    probs = np.zeros((p1.shape[0], len(classes)), dtype=np.float64)
    # map prob of positive class into classes columns
    if 1 in classes:
        probs[:, classes.index(1)] = p1
    if 0 in classes:
        probs[:, classes.index(0)] = 1.0 - p1
    if len(classes) > 2:
        # unlikely for this task; spread residual uniformly
        probs = probs / probs.sum(axis=1, keepdims=True)

    preds = np.asarray(classes)[np.argmax(probs, axis=1)]
    save_prediction_bundle(out_dir, preds, probs, classes)
    print(f"[predict] wrote bundle to {out_dir}  n={preds.shape[0]}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["train", "predict"])
    p.add_argument("--dev-dir", default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--artifacts-dir", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    return p


def main():
    args = build_parser().parse_args()
    if args.mode == "train":
        if not args.dev_dir:
            raise SystemExit("--dev-dir required in train mode")
        cmd_train(args)
    else:
        if not args.data_dir:
            raise SystemExit("--data-dir required in predict mode")
        if not args.artifacts_dir:
            raise SystemExit("--artifacts-dir required in predict mode")
        cmd_predict(args)


if __name__ == "__main__":
    main()