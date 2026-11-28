import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
from catboost import CatBoostClassifier
from superagent.runtime_utils import (
    load_dev_dataset, load_predict_inputs, save_prediction_bundle,
)

SEEDS = [0, 1, 2]

def contrastive_feats(a_list, b_list):
    rows = []
    for a, b in zip(a_list, b_list):
        a = str(a); b = str(b)
        ta = a.lower().split(); tb = b.lower().split()
        sa, sb = set(ta), set(tb)
        inter = sa & sb
        jac = len(inter) / (len(sa | sb) + 1e-6)
        def sty(s):
            n = max(len(s), 1)
            return [
                len(s), len(s.split()), s.count('?'), s.count('!'),
                s.count('"') + s.count("'"), s.count('...'),
                sum(1 for c in s if c.isdigit()) / n,
                sum(1 for c in s if c.isupper()) / n,
                s.count(' you '), s.count(' your '), s.count(" don't "),
                s.count(' this '), s.count(' how '), s.count(' why '),
                s.count(' when '), s.count(' we '), s.count(' i '),
            ]
        fa, fb = sty(a), sty(b)
        diff = [x - y for x, y in zip(fa, fb)]
        rat = [x / (abs(y) + 1.0) for x, y in zip(fa, fb)]
        # longest common token prefix run
        run = 0
        for x, y in zip(ta, tb):
            if x == y: run += 1
            else: break
        rows.append(fa + fb + diff + rat + [jac, len(inter), run, len(inter)/ (len(sa)+1e-6)])
    return np.asarray(rows, dtype=np.float32)

def build_stack(a_list, b_list, word_svd, char_svd, word_vec, char_vec):
    Xa_w = word_svd.transform(word_vec.transform(a_list))
    Xb_w = word_svd.transform(word_vec.transform(b_list))
    Xa_c = char_svd.transform(char_vec.transform(a_list))
    Xb_c = char_svd.transform(char_vec.transform(b_list))
    Xa = np.hstack([Xa_w, Xa_c]); Xb = np.hstack([Xb_w, Xb_c])
    diff = Xa - Xb; adiff = np.abs(diff); prod = Xa * Xb
    style = contrastive_feats(a_list, b_list)
    return np.hstack([diff, adiff, prod, style, Xa, Xb]).astype(np.float32)

def fit_predict_fold(Xtr, ytr, Xva, seed, lgb_rounds=800):
    lgb_model = lgb.LGBMClassifier(
        n_estimators=lgb_rounds, learning_rate=0.05, num_leaves=31,
        min_child_samples=20, subsample=0.85, colsample_bytree=0.7,
        reg_lambda=1.0, random_state=seed, n_jobs=8, verbose=-1,
        objective='binary',
    )
    lgb_model.fit(Xtr, ytr)
    p_lgb = lgb_model.predict_proba(Xva)[:, 1]
    cb_model = CatBoostClassifier(
        iterations=600, depth=5, learning_rate=0.05, l2_leaf_reg=3.0,
        random_seed=seed, verbose=False, allow_writing_files=False,
        thread_count=8,
    )
    cb_model.fit(Xtr, ytr)
    p_cb = cb_model.predict_proba(Xva)[:, 1]
    return (p_lgb + p_cb) / 2.0, lgb_model, cb_model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--dev-dir"); ap.add_argument("--data-dir")
    ap.add_argument("--artifacts-dir"); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    art_dir = out_dir / "model_artifacts"

    if args.mode == "train":
        X, y, folds, splits = load_dev_dataset(args.dev_dir)
        classes = list(splits["classes"])
        task_spec = splits["task_spec"]
        a_col, b_col = task_spec["features"][0], task_spec["features"][1]
        A = X[a_col].astype(str).tolist()
        B = X[b_col].astype(str).tolist()
        y = np.asarray(y); folds = np.asarray(folds)

        # Shared vectorizers fit on A+B
        corpus = A + B
        print("[fit] word TF-IDF...")
        word_vec = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=80000,
                                   sublinear_tf=True, lowercase=True)
        word_vec.fit(corpus)
        print("[fit] char TF-IDF...")
        char_vec = TfidfVectorizer(ngram_range=(3, 5), min_df=2, max_features=80000,
                                   sublinear_tf=True, analyzer='char_wb', lowercase=True)
        char_vec.fit(corpus)

        # SVD fits on full corpus (unsupervised - safe wrt label leakage)
        Wfull = word_vec.transform(corpus)
        Cfull = char_vec.transform(corpus)
        print("[fit] word SVD 256...")
        word_svd = TruncatedSVD(n_components=256, random_state=args.seed)
        word_svd.fit(Wfull)
        print("[fit] char SVD 128...")
        char_svd = TruncatedSVD(n_components=128, random_state=args.seed)
        char_svd.fit(Cfull)

        n_classes = len(classes)
        oof_probs = np.zeros((len(y), n_classes), dtype=np.float32)
        oof_pred = np.zeros(len(y), dtype=np.int64)

        art_dir.mkdir(parents=True, exist_ok=True)
        fold_models = []
        fold_scores = []

        for f in sorted(np.unique(folds)):
            tr_mask = folds != f; va_mask = folds == f
            Atr = [A[i] for i in np.where(tr_mask)[0]]
            Btr = [B[i] for i in np.where(tr_mask)[0]]
            Ava = [A[i] for i in np.where(va_mask)[0]]
            Bva = [B[i] for i in np.where(va_mask)[0]]
            ytr = y[tr_mask]
            print(f"[fold {f}] build features...")
            Xtr = build_stack(Atr, Btr, word_svd, char_svd, word_vec, char_vec)
            Xva = build_stack(Ava, Bva, word_svd, char_svd, word_vec, char_vec)

            probs_sum = np.zeros(Xva.shape[0], dtype=np.float64)
            members = []
            for s in SEEDS:
                p, lgb_m, cb_m = fit_predict_fold(Xtr, ytr, Xva, seed=args.seed + s)
                probs_sum += p
                members.append({"lgb": lgb_m, "cb": cb_m, "seed": args.seed + s})
            p_avg = probs_sum / len(SEEDS)

            oof_probs[va_mask, classes.index(1)] = p_avg
            oof_probs[va_mask, classes.index(0)] = 1.0 - p_avg
            pred_idx = (p_avg >= 0.5).astype(int)
            fold_pred = np.array([classes[i] for i in pred_idx])
            oof_pred[va_mask] = fold_pred
            acc = float((fold_pred == y[va_mask]).mean())
            fold_scores.append(acc)
            print(f"[fold {f}] acc={acc:.4f}")

            # Persist fold members as list of (lgb, cb) pickles
            import pickle
            with open(art_dir / f"fold_{f}_models.pkl", "wb") as fh:
                pickle.dump(members, fh)
            fold_models.append(members)

        import pickle
        with open(art_dir / "shared_vectorizers.pkl", "wb") as fh:
            pickle.dump({"word_vec": word_vec, "char_vec": char_vec,
                         "word_svd": word_svd, "char_svd": char_svd}, fh)
        with open(art_dir / "classes.json", "w") as fh: json.dump(classes, fh)
        with open(art_dir / "task_spec.json", "w") as fh: json.dump(task_spec, fh)

        cv_score = float(np.mean(fold_scores))
        np.save(out_dir / "oof_probs.npy", oof_probs.astype(np.float32))
        np.save(out_dir / "oof_preds.npy", oof_pred.astype(np.int64))
        with open(out_dir / "metrics.json", "w") as fh:
            json.dump({"cv_score": cv_score, "fold_scores": fold_scores,
                       "classes": classes}, fh)
        print(f"[done] CV={cv_score:.4f}")

    elif args.mode == "predict":
        art_dir = Path(args.artifacts_dir)
        with open(art_dir / "task_spec.json") as fh: task_spec = json.load(fh)
        with open(art_dir / "classes.json") as fh: classes = json.load(fh)
        import pickle
        with open(art_dir / "shared_vectorizers.pkl", "rb") as fh:
            shared = pickle.load(fh)
        word_vec, char_vec = shared["word_vec"], shared["char_vec"]
        word_svd, char_svd = shared["word_svd"], shared["char_svd"]

        X_test = load_predict_inputs(args.data_dir, task_spec)
        a_col, b_col = task_spec["features"][0], task_spec["features"][1]
        A = X_test[a_col].astype(str).tolist()
        B = X_test[b_col].astype(str).tolist()

        Xfeat = build_stack(A, B, word_svd, char_svd, word_vec, char_vec)

        fold_files = sorted(art_dir.glob("fold_*_models.pkl"))
        fold_preds = []
        for fp in fold_files:
            with open(fp, "rb") as fh:
                members = pickle.load(fh)
            probs_sum = np.zeros(Xfeat.shape[0], dtype=np.float64)
            for m in members:
                pl = m["lgb"].predict_proba(Xfeat)[:, 1]
                pc = m["cb"].predict_proba(Xfeat)[:, 1]
                probs_sum += (pl + pc) / 2.0
            fold_preds.append(probs_sum / len(members))

        p_final = np.mean(np.stack(fold_preds, axis=0), axis=0)
        probs = np.stack([1.0 - p_final, p_final], axis=1).astype(np.float32)
        pred_idx = (p_final >= 0.5).astype(int)
        preds = np.array([classes[i] for i in pred_idx])
        save_prediction_bundle(str(out_dir), preds, probs, classes)
        print(f"[predict] wrote {len(preds)} preds to {out_dir}")

if __name__ == "__main__":
    main()