import os, json, argparse, random
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import joblib

from superagent.runtime_utils import (
    load_dev_dataset, load_predict_inputs, save_prediction_bundle,
)

MAX_FEATURES = 40000
NGRAM_RANGE = (1, 2)


def set_seed(s):
    random.seed(s); np.random.seed(s)


def resolve_text_columns(X, task_spec):
    feats = task_spec.get("features") or ["headline_A", "headline_B"]
    a_col, b_col = feats[0], feats[1]
    a = X[a_col].fillna("").astype(str).tolist()
    b = X[b_col].fillna("").astype(str).tolist()
    return a, b


def build_text(a, b):
    """Combined text for a pair; captures both sides + interaction cues."""
    # Simple symmetric-ish features: concatenate both headlines
    out = []
    for x, y in zip(a, b):
        out.append(x + " </s> " + y)
    return out


def fit_vectorizer(texts):
    vec = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
        sublinear_tf=True,
        min_df=2,
        dtype=np.float32,
    )
    vec.fit(texts)
    return vec


def transform_pair(vec, a, b):
    # Forward features
    tf = vec.transform(build_text(a, b))
    tb = vec.transform(build_text(b, a))
    # Symmetric average of forward and swapped features (cheap TTA)
    return (tf + tb) * 0.5


def train(args):
    set_seed(args.seed)
    X, y, folds, splits = load_dev_dataset(args.dev_dir)
    classes = list(splits["classes"])
    task_spec = splits["task_spec"]
    A, B = resolve_text_columns(X, task_spec)
    y = np.asarray(y)
    folds = np.asarray(folds)
    fold_ids = sorted(np.unique(folds))
    n_classes = len(classes)

    art_dir = Path(args.out_dir) / "model_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    oof_probs = np.zeros((len(y), n_classes), dtype=np.float32)
    fold_scores = []

    for k in fold_ids:
        set_seed(args.seed + int(k))
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]

        a_tr = [A[i] for i in tr_idx]
        b_tr = [B[i] for i in tr_idx]
        y_tr = y[tr_idx]
        a_va = [A[i] for i in va_idx]
        b_va = [B[i] for i in va_idx]
        y_va = y[va_idx]

        # Fit vectorizer only on training text (fold-safe)
        vec = fit_vectorizer(build_text(a_tr, b_tr))
        Xtr = transform_pair(vec, a_tr, b_tr)
        Xva = transform_pair(vec, a_va, b_va)

        clf = LogisticRegression(
            C=2.0, max_iter=200, solver="liblinear", n_jobs=None,
        )
        clf.fit(Xtr, y_tr)

        proba_va = clf.predict_proba(Xva).astype(np.float32)
        # Align classes
        if list(clf.classes_) != classes:
            aligned = np.zeros((len(va_idx), n_classes), dtype=np.float32)
            for ci, c in enumerate(clf.classes_):
                aligned[:, classes.index(c)] = proba_va[:, ci]
            proba_va = aligned

        oof_probs[va_idx] = proba_va
        pred_va = np.array([classes[i] for i in proba_va.argmax(axis=1)])
        fold_scores.append(float((pred_va == y_va).mean()))

        ckpt_dir = art_dir / f"fold_{int(k)}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(vec, ckpt_dir / "vectorizer.joblib")
        joblib.dump(clf, ckpt_dir / "model.joblib")

    oof_preds = np.array([classes[i] for i in oof_probs.argmax(axis=1)])
    cv_score = float((oof_preds == y).mean())

    np.save(Path(args.out_dir) / "oof_probs.npy", oof_probs.astype(np.float32))
    np.save(Path(args.out_dir) / "oof_preds.npy", oof_preds)
    with open(Path(args.out_dir) / "metrics.json", "w") as f:
        json.dump({"cv_score": cv_score, "fold_scores": fold_scores, "classes": classes}, f)
    with open(art_dir / "classes.json", "w") as f:
        json.dump(classes, f)
    with open(art_dir / "task_spec.json", "w") as f:
        json.dump(task_spec, f)


def predict(args):
    art_dir = Path(args.artifacts_dir)
    with open(art_dir / "task_spec.json") as f:
        task_spec = json.load(f)
    with open(art_dir / "classes.json") as f:
        classes = json.load(f)

    X_test = load_predict_inputs(args.data_dir, task_spec)
    A, B = resolve_text_columns(X_test, task_spec)

    fold_dirs = sorted([d for d in art_dir.iterdir() if d.is_dir() and d.name.startswith("fold_")])
    assert len(fold_dirs) > 0, "no fold models found"

    all_probs = []
    for fd in fold_dirs:
        vec = joblib.load(fd / "vectorizer.joblib")
        clf = joblib.load(fd / "model.joblib")
        Xt = transform_pair(vec, A, B)
        p = clf.predict_proba(Xt).astype(np.float32)
        if list(clf.classes_) != classes:
            aligned = np.zeros((Xt.shape[0], len(classes)), dtype=np.float32)
            for ci, c in enumerate(clf.classes_):
                aligned[:, classes.index(c)] = p[:, ci]
            p = aligned
        all_probs.append(p)

    probs = np.mean(np.stack(all_probs, axis=0), axis=0).astype(np.float32)
    pred_idx = probs.argmax(axis=1)
    preds = np.array([classes[i] for i in pred_idx])
    save_prediction_bundle(args.out_dir, preds, probs, classes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "predict"], required=True)
    parser.add_argument("--dev-dir", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--artifacts-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if args.mode == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()