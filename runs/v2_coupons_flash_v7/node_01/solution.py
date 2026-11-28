import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from superagent.runtime_utils import load_dev_dataset, load_predict_inputs, save_prediction_bundle

FREQ_COLS = ["Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20", "Restaurant20To50"]
ORD_MAPS = {
    "income": {"Less than $12500": 0, "$12500 - $24999": 1, "$25000 - $37499": 2, "$37500 - $49999": 3,
               "$50000 - $62499": 4, "$62500 - $74999": 5, "$75000 - $87499": 6, "$87500 - $99999": 7, "$100000 or More": 8},
    "age": {"21": 1, "26": 1, "31": 2, "36": 2, "41": 3, "46": 4, "50plus": 5, "below21": 0},
}
FREQ_MAPS = {"never": 0, "less1": 1, "1~3": 2, "4~8": 3, "gt8": 4}
TIME_TO_HOUR = {"7AM": 7, "10AM": 10, "2PM": 14, "6PM": 18, "10PM": 22}
EXP_MAP = {"2h": 2, "1d": 24}

CAT_RAW = ["coupon", "expiration", "gender", "maritalStatus", "education", "occupation", "time"]
CAT_ENG = ["coupon_exp", "time_coupon", "occ_income", "mar_children"]
CAT_ALL = CAT_RAW + CAT_ENG
TE_COLS = ["occupation", "income", "coupon_exp", "time_coupon", "occ_income"]

# Keep raw source columns used by freq/TE; do not drop them here.
KEEP_RAW = set(CAT_ALL) | set(TE_COLS) | {"coupon", "expiration", "maritalStatus", "has_children"}

DROP_RAW_AFTER_ORD = ["temperature", "age", "income", "Bar", "CoffeeHouse", "CarryAway",
                      "RestaurantLessThan20", "Restaurant20To50"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Ensure required source columns exist (defensive for predict).
    for c in ["temperature", "time", "coupon", "expiration", "gender", "age", "maritalStatus",
              "has_children", "education", "occupation", "income"] + FREQ_COLS + \
             ["toCoupon_GEQ5min", "toCoupon_GEQ15min", "toCoupon_GEQ25min", "direction_same", "direction_opp"]:
        if c not in df.columns:
            df[c] = np.nan

    df["temperature_n"] = pd.to_numeric(df["temperature"], errors="coerce").astype(np.float32)
    df["hour"] = df["time"].astype(str).map(TIME_TO_HOUR).astype(np.float32)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24).astype(np.float32)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24).astype(np.float32)
    df["exp_hours"] = df["expiration"].astype(str).map(EXP_MAP).astype(np.float32)
    df["age_ord"] = df["age"].astype(str).map(ORD_MAPS["age"]).astype(np.float32)
    df["income_ord"] = df["income"].astype(str).map(ORD_MAPS["income"]).astype(np.float32)
    for c in FREQ_COLS:
        df[c + "_ord"] = df[c].astype(str).map(FREQ_MAPS).astype(np.float32)
    df["has_children_n"] = pd.to_numeric(df["has_children"], errors="coerce").astype(np.float32)
    for c in ["toCoupon_GEQ5min", "toCoupon_GEQ15min", "toCoupon_GEQ25min", "direction_same", "direction_opp"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
    df["dir_sum"] = (df["direction_same"].fillna(0) + df["direction_opp"].fillna(0)).astype(np.float32)
    df["geq_sum"] = (df["toCoupon_GEQ15min"].fillna(0) + df["toCoupon_GEQ25min"].fillna(0)).astype(np.float32)
    df["coupon_exp"] = df["coupon"].astype(str) + "|" + df["expiration"].astype(str)
    df["time_coupon"] = df["time"].astype(str) + "|" + df["coupon"].astype(str)
    df["occ_income"] = df["occupation"].astype(str) + "|" + df["income"].astype(str)
    df["mar_children"] = df["maritalStatus"].astype(str) + "|" + df["has_children"].astype(str)

    to_drop = [c for c in DROP_RAW_AFTER_ORD if c in df.columns and c not in KEEP_RAW]
    df = df.drop(columns=to_drop, errors="ignore")
    return df


def _safe_str(s: pd.Series) -> pd.Series:
    return s.fillna("__MISSING__").astype(str)


def fit_te(train_df, col, y_tr, n_inner=5, smooth=20, seed=42):
    prior = float(y_tr.mean())
    tr_te = np.full(len(train_df), prior, dtype=np.float32)
    skf = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    vals = _safe_str(train_df[col]).values
    for tr_idx, va_idx in skf.split(train_df, y_tr):
        grp = pd.DataFrame({"v": vals[tr_idx], "y": y_tr[tr_idx]}).groupby("v")["y"].agg(["mean", "count"])
        sm = ((grp["mean"] * grp["count"] + prior * smooth) / (grp["count"] + smooth)).to_dict()
        tr_te[va_idx] = pd.Series(vals[va_idx]).map(sm).fillna(prior).values
    grp = pd.DataFrame({"v": vals, "y": y_tr}).groupby("v")["y"].agg(["mean", "count"])
    sm = ((grp["mean"] * grp["count"] + prior * smooth) / (grp["count"] + smooth))
    return tr_te, sm.to_dict(), prior


def apply_te(df, col, mapping, prior):
    return _safe_str(df[col]).map(mapping).fillna(prior).values.astype(np.float32)


def build_features(tr: pd.DataFrame, va_list, y_tr, seed=42):
    tr = tr.copy()
    vas = [v.copy() for v in va_list]

    freq_maps = {}
    for c in CAT_ALL:
        vc = _safe_str(tr[c]).value_counts(normalize=True)
        freq_maps[c] = {str(k): float(v) for k, v in vc.to_dict().items()}
        tr[c + "_freq"] = _safe_str(tr[c]).map(freq_maps[c]).astype(np.float32).fillna(0.0)
        for v in vas:
            v[c + "_freq"] = _safe_str(v[c]).map(freq_maps[c]).astype(np.float32).fillna(0.0)

    te_maps = {}
    te_priors = {}
    for col in TE_COLS:
        tr_te, mapping, prior = fit_te(tr, col, y_tr, seed=seed)
        tr[col + "_te"] = tr_te
        te_maps[col] = {str(k): float(v) for k, v in mapping.items()}
        te_priors[col] = prior
        for v in vas:
            v[col + "_te"] = apply_te(v, col, te_maps[col], prior)

    feat_cols = list(tr.columns)
    X_tr = _finalize_dtypes(tr[feat_cols].copy(), cat_categories=None)
    cat_categories = {c: [str(x) for x in X_tr[c].cat.categories] for c in CAT_ALL if c in X_tr.columns}
    X_vas = [_finalize_dtypes(v[feat_cols].copy(), cat_categories=cat_categories) for v in vas]

    stats = {"freq_maps": freq_maps, "te_maps": te_maps, "te_priors": te_priors,
             "cat_categories": cat_categories}
    return X_tr, X_vas, feat_cols, CAT_ALL, stats


def _finalize_dtypes(df: pd.DataFrame, cat_categories=None) -> pd.DataFrame:
    for c in list(df.columns):
        if c in CAT_ALL:
            s = _safe_str(df[c])
            if cat_categories is not None and c in cat_categories:
                cats = pd.Index([str(x) for x in cat_categories[c]])
                df[c] = pd.Categorical(s, categories=cats)
            else:
                df[c] = pd.Categorical(s)
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
    return df


def apply_features(df: pd.DataFrame, feat_cols, stats) -> pd.DataFrame:
    df = df.copy()
    freq_maps = stats["freq_maps"]
    te_maps = stats["te_maps"]
    te_priors = stats["te_priors"]
    cat_categories = stats["cat_categories"]
    for c in CAT_ALL:
        if c in freq_maps:
            df[c + "_freq"] = _safe_str(df[c]).map(freq_maps[c]).astype(np.float32).fillna(0.0)
    for col in TE_COLS:
        df[col + "_te"] = apply_te(df, col, te_maps[col], te_priors[col])

    X = pd.DataFrame(index=df.index)
    for c in feat_cols:
        if c in df.columns:
            X[c] = df[c]
        else:
            X[c] = np.nan
    X = _finalize_dtypes(X, cat_categories=cat_categories)
    return X


def tune_threshold(probs, y_idx):
    best_t, best_a = 0.5, -1.0
    for t in np.linspace(0.2, 0.8, 61):
        pred = (probs >= t).astype(int)
        a = accuracy_score(y_idx, pred)
        if a > best_a:
            best_a, best_t = a, t
    return float(best_t), float(best_a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "predict"])
    ap.add_argument("--dev-dir")
    ap.add_argument("--data-dir")
    ap.add_argument("--artifacts-dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "train":
        art_dir = out_dir / "model_artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        X, y, folds, splits = load_dev_dataset(args.dev_dir)
        classes = list(splits["classes"])
        y = np.asarray(y)
        df = engineer(pd.DataFrame(X).copy())
        y_idx = np.array([classes.index(v) for v in y])

        unique_folds = sorted(np.unique(folds))
        K = len(classes)
        oof_probs = np.zeros((len(y), K), dtype=np.float32)
        fold_scores = []
        models_meta = []

        params = dict(objective="binary" if K == 2 else "multiclass",
                      metric="binary_logloss" if K == 2 else "multi_logloss",
                      num_leaves=47, learning_rate=0.04, feature_fraction=0.8,
                      bagging_fraction=0.8, bagging_freq=1, min_data_in_leaf=30,
                      verbose=-1, seed=args.seed, num_threads=8)
        if K > 2:
            params["num_class"] = K

        for f in unique_folds:
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]
            tr_df = df.iloc[tr_idx].reset_index(drop=True)
            va_df = df.iloc[va_idx].reset_index(drop=True)
            y_tr = y_idx[tr_idx]
            y_va = y_idx[va_idx]

            X_tr, (X_va,), feat_cols, cats, stats = build_features(tr_df, [va_df], y_tr, seed=args.seed)

            dtrain = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cats, free_raw_data=False)
            dval = lgb.Dataset(X_va, label=y_va, categorical_feature=cats,
                               reference=dtrain, free_raw_data=False)
            model = lgb.train(params, dtrain, num_boost_round=3000, valid_sets=[dval],
                              callbacks=[lgb.early_stopping(150, verbose=False)])
            probs_va = model.predict(X_va, num_iteration=model.best_iteration)
            probs_va = np.asarray(probs_va)
            if K == 2:
                if probs_va.ndim == 1:
                    probs_va = np.stack([1 - probs_va, probs_va], axis=1)
            else:
                if probs_va.ndim == 1:
                    probs_va = probs_va.reshape(len(X_va), K)
            oof_probs[va_idx] = probs_va.astype(np.float32)
            fold_scores.append(float(accuracy_score(y_va, probs_va.argmax(axis=1))))
            model.save_model(str(art_dir / f"lgb_fold{f}.txt"))
            stats_path = art_dir / f"stats_fold{f}.json"
            json.dump({"feat_cols": feat_cols, "cats": cats,
                       "freq_maps": stats["freq_maps"],
                       "te_maps": stats["te_maps"],
                       "te_priors": stats["te_priors"],
                       "cat_categories": stats["cat_categories"]},
                      open(stats_path, "w"))
            models_meta.append({"fold": int(f), "feat_cols": feat_cols, "cats": cats,
                                "stats_file": stats_path.name})
            print(f"[fold {f}] acc={fold_scores[-1]:.4f} best_iter={model.best_iteration}")

        best_t = 0.5
        if K == 2:
            best_t, _ = tune_threshold(oof_probs[:, 1], y_idx)
            final_pred_idx = (oof_probs[:, 1] >= best_t).astype(int)
        else:
            final_pred_idx = oof_probs.argmax(axis=1)
        oof_preds = np.array([classes[i] for i in final_pred_idx])
        cv_score = float(accuracy_score(y, oof_preds))

        np.save(out_dir / "oof_probs.npy", oof_probs.astype(np.float32), allow_pickle=False)
        np.save(out_dir / "oof_preds.npy", oof_preds, allow_pickle=False)
        json.dump({"cv_score": cv_score,
                   "fold_scores": fold_scores,
                   "classes": classes,
                   "threshold": float(best_t)},
                  open(out_dir / "metrics.json", "w"))
        json.dump(classes, open(art_dir / "classes.json", "w"))
        json.dump(splits["task_spec"], open(art_dir / "task_spec.json", "w"))
        json.dump({"models": models_meta, "threshold": float(best_t), "classes": classes},
                  open(art_dir / "model_meta.json", "w"))

    else:
        art_dir = Path(args.artifacts_dir)
        task_spec = json.load(open(art_dir / "task_spec.json"))
        classes = json.load(open(art_dir / "classes.json"))
        meta = json.load(open(art_dir / "model_meta.json"))
        threshold = float(meta.get("threshold", 0.5))

        X_test = load_predict_inputs(args.data_dir, task_spec)
        df_test = engineer(pd.DataFrame(X_test).copy())

        K = len(classes)
        all_probs = np.zeros((len(df_test), K), dtype=np.float64)
        n_models = 0
        for m in meta["models"]:
            stats = json.load(open(art_dir / m["stats_file"]))
            X_te = apply_features(df_test, m["feat_cols"], stats)
            model = lgb.Booster(model_file=str(art_dir / f"lgb_fold{m['fold']}.txt"))
            p = np.asarray(model.predict(X_te))
            if K == 2:
                if p.ndim == 1:
                    p = np.stack([1 - p, p], axis=1)
            else:
                if p.ndim == 1:
                    p = p.reshape(len(X_te), K)
            all_probs += p
            n_models += 1
        all_probs /= max(n_models, 1)
        probs = all_probs.astype(np.float32)

        if K == 2:
            pred_idx = (probs[:, 1] >= threshold).astype(int)
        else:
            pred_idx = probs.argmax(axis=1)
        preds = np.array([classes[i] for i in pred_idx])

        save_prediction_bundle(str(out_dir), preds, probs, classes)
        print(f"[predict] n={len(preds)} classes={classes} threshold={threshold:.3f}")


if __name__ == "__main__":
    main()