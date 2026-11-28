import argparse
import json
import re
import string
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from superagent.runtime_utils import (
    load_dev_dataset,
    load_predict_inputs,
    save_prediction_bundle,
)

PRONOUN = re.compile(r"\b(i|you|we|he|she|they|my|your|our)\b", re.I)
PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}]")


def style_feats(a, b):
    ta, tb = a.split(), b.split()
    sa, sb = set(ta), set(tb)
    inter = len(sa & sb)
    union = len(sa | sb) or 1

    def cnt(s, ch):
        return s.count(ch)

    def caps(s):
        al = [c for c in s if c.isalpha()]
        return sum(1 for c in al if c.isupper()) / (len(al) or 1)

    def row(a, b):
        la, lb = len(a), len(b)
        return [
            la, lb, la - lb, la / (lb + 1), abs(la - lb),
            len(ta), len(tb), len(ta) - len(tb),
            cnt(a, "?"), cnt(b, "?"), cnt(a, "!"), cnt(b, "!"),
            len(re.findall(r"\d", a)), len(re.findall(r"\d", b)),
            caps(a), caps(b),
            cnt(a, '"') + cnt(a, "'"), cnt(b, '"') + cnt(b, "'"),
            len(PRONOUN.findall(a)), len(PRONOUN.findall(b)),
            len(PUNCT_RE.findall(a)), len(PUNCT_RE.findall(b)),
            inter, inter / union, len(sa - sb), len(sb - sa),
        ]

    return row(a, b) + row(b, a)


def build_text_views(texts):
    A = [str(t) if t is not None else "" for t in texts[:, 0]]
    B = [str(t) if t is not None else "" for t in texts[:, 1]]
    return A, B


def pair_block(vA, vB):
    return hstack(
        [
            (vA - vB).tocsr(),
            abs(vA - vB).tocsr(),
            vA.multiply(vB).tocsr(),
        ]
    ).tocsr()


def featurize(A_, B_, word_vec, char_vec):
    wA = word_vec.transform(A_)
    wB = word_vec.transform(B_)
    cA = char_vec.transform(A_)
    cB = char_vec.transform(B_)
    style = np.asarray([style_feats(a, b) for a, b in zip(A_, B_)], dtype=np.float32)
    return hstack(
        [pair_block(wA, wB), pair_block(cA, cB), csr_matrix(style)]
    ).tocsr()


def extract_texts(X, feat_cols):
    if isinstance(X, pd.DataFrame):
        cols = list(feat_cols)
        sub = X[cols].astype(str).fillna("")
        return sub.values
    return np.asarray(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "predict"])
    ap.add_argument("--dev-dir")
    ap.add_argument("--data-dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--artifacts-dir")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    np.random.seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.mode == "train":
        X, y, folds, splits = load_dev_dataset(args.dev_dir)
        classes = list(splits["classes"])
        feat_cols = splits["task_spec"]["features"]
        texts = extract_texts(X, feat_cols)
        y = np.asarray(y)
        folds = np.asarray(folds)
        A, B = build_text_views(texts)
        n = len(y)
        n_cls = len(classes)

        oof_probs = np.zeros((n, n_cls), dtype=np.float32)
        oof_preds = np.zeros(n, dtype=y.dtype)
        fold_scores = []
        artifact_dir = out / "model_artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)

        def make_model():
            return LogisticRegression(
                max_iter=1000,
                C=2.0,
                class_weight="balanced",
                solver="liblinear",
                random_state=args.seed,
            )

        for f in sorted(np.unique(folds)):
            tr = folds != f
            va = folds == f
            tr_idx = np.where(tr)[0]
            va_idx = np.where(va)[0]
            A_tr = [A[i] for i in tr_idx]
            B_tr = [B[i] for i in tr_idx]
            A_va = [A[i] for i in va_idx]
            B_va = [B[i] for i in va_idx]
            ya = y[tr]

            word_vec = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=3,
                max_features=30000,
                sublinear_tf=True,
                lowercase=True,
            )
            char_vec = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 4),
                min_df=3,
                max_features=30000,
                sublinear_tf=True,
                lowercase=True,
            )
            word_vec.fit(A_tr + B_tr)
            char_vec.fit(A_tr + B_tr)

            F_tr = featurize(A_tr, B_tr, word_vec, char_vec)
            model = make_model()
            model.fit(F_tr, ya)
            cls_idx = [list(model.classes_).index(c) for c in classes]

            F_va = featurize(A_va, B_va, word_vec, char_vec)
            fold_probs = model.predict_proba(F_va)[:, cls_idx].astype(np.float32)

            oof_probs[va] = fold_probs
            pred_idx = fold_probs.argmax(axis=1)
            oof_preds[va] = np.array([classes[i] for i in pred_idx])
            acc = accuracy_score(y[va], oof_preds[va])
            fold_scores.append(float(acc))

            with open(artifact_dir / f"fold_{int(f)}.pkl", "wb") as fh:
                pickle.dump(
                    {
                        "models": {"logreg": model},
                        "word_vec": word_vec,
                        "char_vec": char_vec,
                        "classes": list(classes),
                    },
                    fh,
                )

        with open(artifact_dir / "classes.json", "w") as fh:
            json.dump(classes, fh)
        with open(artifact_dir / "task_spec.json", "w") as fh:
            json.dump(splits["task_spec"], fh)

        np.save(out / "oof_probs.npy", oof_probs.astype(np.float32))
        np.save(out / "oof_preds.npy", oof_preds)
        cv_score = float(np.mean(fold_scores))
        with open(out / "metrics.json", "w") as fh:
            json.dump(
                {"cv_score": cv_score, "fold_scores": fold_scores, "classes": classes},
                fh,
            )
        print(f"CV accuracy: {cv_score:.4f} | folds: {fold_scores}")

    else:
        artifact_dir = Path(args.artifacts_dir)
        with open(artifact_dir / "task_spec.json") as fh:
            task_spec = json.load(fh)
        with open(artifact_dir / "classes.json") as fh:
            classes = json.load(fh)

        X_test = load_predict_inputs(args.data_dir, task_spec)
        feat_cols = task_spec["features"]
        texts = extract_texts(X_test, feat_cols)
        A, B = build_text_views(texts)

        fold_files = sorted(artifact_dir.glob("fold_*.pkl"))
        if not fold_files:
            raise RuntimeError(f"No fold artifacts found in {artifact_dir}")

        all_probs = np.zeros((len(A), len(classes)), dtype=np.float32)
        n_models = 0
        for fp in fold_files:
            with open(fp, "rb") as fh:
                bundle = pickle.load(fh)
            models = bundle["models"]
            word_vec = bundle["word_vec"]
            char_vec = bundle["char_vec"]
            F = featurize(A, B, word_vec, char_vec)
            for m in models.values():
                cls_idx = [list(m.classes_).index(c) for c in classes]
                p = m.predict_proba(F)[:, cls_idx]
                all_probs += p.astype(np.float32)
                n_models += 1
        all_probs /= max(n_models, 1)
        preds = np.array([classes[i] for i in all_probs.argmax(axis=1)])
        save_prediction_bundle(args.out_dir, preds, all_probs, classes)
        print(f"Predictions saved: {len(preds)} rows")


if __name__ == "__main__":
    main()