import argparse, json, os, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import xgboost as xgb

from superagent.runtime_utils import load_dev_dataset, load_predict_inputs, save_prediction_bundle

SEEDS = [42, 1337, 2024]
N_SPLITS_INNER = 5
SMOOTH = 20.0

TE_COLS = ["occupation", "income", "ix_coupon_exp", "ix_time_coupon", "ix_occ_inc"]


def build_features(df: pd.DataFrame):
    """Engineer numeric + raw-categorical columns (label-free only)."""
    d = df.copy()
    d["temperature_num"] = pd.to_numeric(d["temperature"], errors="coerce")
    tmap = {"7AM": 7, "8AM": 8, "9AM": 9, "10AM": 10, "2PM": 14, "6PM": 18,
            "7AM ": 7, "10PM": 22}
    d["hour"] = d["time"].astype(str).map(tmap).fillna(12).astype(float)
    d["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24.0)
    d["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24.0)
    d["exp_hours"] = d["expiration"].astype(str).map({"2h": 2, "1d": 24, "2h ": 2, "1d ": 24}).fillna(12).astype(float)
    inc_rank = {"Less than $12500": 0, "$12500 - $24999": 1, "$25000 - $37499": 2,
                "$37500 - $49999": 3, "$50000 - $62499": 4, "$62500 - $74999": 5,
                "$75000 - $87499": 6, "$87500 - $99999": 7, "$100000 or More": 8}
    freq_rank = {"never": 0, "less1": 1, "1~3": 2, "4~8": 3, "gt8": 4}
    d["income_rank"] = d["income"].astype(str).map(inc_rank).fillna(-1).astype(float)
    d["age_num"] = pd.to_numeric(d["age"], errors="coerce")
    for c in ["Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20", "Restaurant20To50"]:
        d[f"{c}_rank"] = d[c].astype(str).map(freq_rank).fillna(-1).astype(float)
    for c in ["has_children", "toCoupon_GEQ5min", "toCoupon_GEQ15min", "toCoupon_GEQ25min",
              "direction_same", "direction_opp"]:
        d[f"{c}_num"] = pd.to_numeric(d[c], errors="coerce").fillna(0).astype(float)

    def cat_str(s):
        return s.fillna("__MISSING__").astype(str)
    d["ix_coupon_exp"] = cat_str(d["coupon"]) + "|" + cat_str(d["expiration"])
    d["ix_time_coupon"] = cat_str(d["time"]) + "|" + cat_str(d["coupon"])
    d["ix_occ_inc"] = cat_str(d["occupation"]) + "|" + cat_str(d["income"])
    d["ix_dir"] = cat_str(d["direction_same"]) + "|" + cat_str(d["direction_opp"])
    d["ix_child_marital"] = cat_str(d["has_children"]) + "|" + cat_str(d["maritalStatus"])
    d["ix_coupon_dir"] = cat_str(d["coupon"]) + "|" + cat_str(d["direction_same"])

    freq_cols = ["coupon", "time", "expiration", "occupation", "income", "age",
                 "ix_coupon_exp", "ix_time_coupon", "ix_occ_inc"]
    for c in freq_cols:
        d[f"freq_{c}"] = cat_str(d[c]).map(cat_str(d[c]).value_counts()).astype(float)

    raw_cats = ["coupon", "time", "expiration", "gender", "maritalStatus", "has_children",
                "education", "occupation", "income", "Bar", "CoffeeHouse", "CarryAway",
                "RestaurantLessThan20", "Restaurant20To50",
                "ix_coupon_exp", "ix_time_coupon", "ix_occ_inc", "ix_dir",
                "ix_child_marital", "ix_coupon_dir"]
    num_cols = ["temperature_num", "hour", "hour_sin", "hour_cos", "exp_hours",
                "income_rank", "age_num", "Bar_rank", "CoffeeHouse_rank",
                "CarryAway_rank", "RestaurantLessThan20_rank", "Restaurant20To50_rank",
                "has_children_num", "toCoupon_GEQ5min_num", "toCoupon_GEQ15min_num",
                "toCoupon_GEQ25min_num", "direction_same_num", "direction_opp_num"] + \
               [f"freq_{c}" for c in freq_cols]
    return d, num_cols, raw_cats


def fit_te_maps(tr_df, y_tr, te_cols, seed):
    """Fit per-column smoothed target encoding maps using inner-KFold OOF on training rows."""
    global_mean = float(np.mean(y_tr))
    skf = StratifiedKFold(n_splits=N_SPLITS_INNER, shuffle=True, random_state=seed)
    maps = {}
    for c in te_cols:
        tr_vals = tr_df[c].fillna("__MISSING__").astype(str).values
        # OOF encoding on training rows (used only for training features)
        oof = np.full(len(tr_df), global_mean, dtype=np.float32)
        for itr, iva in skf.split(tr_vals, y_tr):
            s_tr = pd.Series(tr_vals[itr])
            y_tr_s = pd.Series(y_tr[itr])
            agg = pd.DataFrame({"k": s_tr.values, "y": y_tr_s.values}).groupby("k")["y"].agg(["sum", "count"])
            enc = (agg["sum"] + SMOOTH * global_mean) / (agg["count"] + SMOOTH)
            mapped = pd.Series(tr_vals[iva]).map(enc).fillna(global_mean).values.astype(np.float32)
            oof[iva] = mapped
        # Full-train encoder used to map val/test rows
        s_tr_full = pd.Series(tr_vals)
        y_tr_full = pd.Series(y_tr)
        agg_full = pd.DataFrame({"k": s_tr_full.values, "y": y_tr_full.values}).groupby("k")["y"].agg(["sum", "count"])
        enc_full = (agg_full["sum"] + SMOOTH * global_mean) / (agg_full["count"] + SMOOTH)
        maps[c] = {"oof": oof, "encoder": enc_full, "global_mean": global_mean}
    return maps


def to_category_from_train(tr_s, va_s):
    """Return pd.Categorical series for train & val aligned on categories from train."""
    cats = pd.Categorical(tr_s).categories
    unseen = set(va_s.unique()) - set(cats)
    if unseen:
        cats = cats.append(pd.Index(sorted(unseen)))
    return pd.Categorical(tr_s, categories=cats), pd.Categorical(va_s, categories=cats), list(cats)


def fit_fold(X_tr, y_tr, X_va, y_va, seed, n_estimators_max=2000):
    dtr = xgb.DMatrix(X_tr, label=y_tr, enable_categorical=True)
    dva = xgb.DMatrix(X_va, label=y_va, enable_categorical=True)
    params = {
        "objective": "binary:logistic", "eval_metric": "logloss",
        "tree_method": "hist", "max_depth": 6, "learning_rate": 0.04,
        "colsample_bytree": 0.8, "subsample": 0.8, "min_child_weight": 3,
        "reg_lambda": 1.0, "reg_alpha": 0.0, "seed": seed, "nthread": 8,
        "max_cat_to_onehot": 5, "max_cat_threshold": 32,
    }
    bst = xgb.train(params, dtr, num_boost_round=n_estimators_max,
                    evals=[(dva, "va")], early_stopping_rounds=60, verbose_eval=False)
    best_it = bst.best_iteration + 1
    p_va = bst.predict(dva, iteration_range=(0, best_it))
    return bst, p_va, best_it


def tune_threshold(y, probs):
    best_t, best_acc = 0.5, -1.0
    for t in np.linspace(0.30, 0.70, 81):
        acc = accuracy_score(y, (probs >= t).astype(int))
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    return best_t, best_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "predict"])
    ap.add_argument("--dev-dir", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--artifacts-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "train":
        X, y, folds, splits = load_dev_dataset(args.dev_dir)
        classes = list(splits["classes"])
        task_spec = splits["task_spec"]
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y = np.asarray(y).astype(int)
        folds = np.asarray(folds)

        full_df, num_cols, raw_cats = build_features(df)
        feat_cols = num_cols + raw_cats + [f"te_{c}" for c in TE_COLS]

        fold_scores, oof_probs = [], np.zeros((len(y), len(classes)), dtype=np.float32)
        art_dir = out_dir / "model_artifacts"; art_dir.mkdir(parents=True, exist_ok=True)

        for fold_id in sorted(np.unique(folds)):
            tr_idx = np.where(folds != fold_id)[0]
            va_idx = np.where(folds == fold_id)[0]
            tr_df = full_df.iloc[tr_idx].reset_index(drop=True)
            va_df = full_df.iloc[va_idx].reset_index(drop=True)
            y_tr = y[tr_idx]; y_va = y[va_idx]

            seed_probs = np.zeros(len(va_idx), dtype=np.float32)
            for s in SEEDS:
                maps = fit_te_maps(tr_df, y_tr, TE_COLS, seed=s + int(fold_id))
                tr_e = tr_df.copy(); va_e = va_df.copy()
                for c in TE_COLS:
                    tr_e[f"te_{c}"] = maps[c]["oof"]
                    va_e[f"te_{c}"] = pd.Series(va_e[c].fillna("__MISSING__").astype(str)).map(maps[c]["encoder"]).fillna(maps[c]["global_mean"]).values.astype(np.float32)

                # categorical alignment (train-derived categories)
                cat_categories = {}
                for c in raw_cats:
                    tr_s = tr_e[c].fillna("__MISSING__").astype(str)
                    va_s = va_e[c].fillna("__MISSING__").astype(str)
                    tr_cat, va_cat, cats = to_category_from_train(tr_s, va_s)
                    tr_e[c] = tr_cat
                    va_e[c] = va_cat
                    cat_categories[c] = [str(x) for x in cats]

                X_tr = tr_e[feat_cols]; X_va = va_e[feat_cols]
                bst, p_va, best_it = fit_fold(X_tr, y_tr, X_va, y_va, seed=s)
                seed_probs += p_va
                model_name = f"xgb_f{fold_id}_s{s}.json"
                bst.save_model(str(art_dir / model_name))
                # persist TE encoders and category alignment
                te_payload = {c: {"encoder_keys": [str(k) for k in maps[c]["encoder"].index],
                                  "encoder_vals": maps[c]["encoder"].astype(float).tolist(),
                                  "global_mean": float(maps[c]["global_mean"])} for c in TE_COLS}
                meta = {"best_it": int(best_it), "seed": int(s),
                        "te": te_payload, "cat_categories": cat_categories,
                        "feat_cols": feat_cols, "raw_cats": raw_cats,
                        "te_cols": TE_COLS, "num_cols": num_cols}
                with open(art_dir / f"xgb_f{fold_id}_s{s}_meta.json", "w") as f:
                    json.dump(meta, f)
            p_va = seed_probs / len(SEEDS)
            oof_probs[va_idx, 1] = p_va
            oof_probs[va_idx, 0] = 1.0 - p_va
            acc = accuracy_score(y_va, (p_va >= 0.5).astype(int))
            fold_scores.append(float(acc))
            print(f"fold {fold_id} acc@0.5={acc:.4f}")

        best_t, best_acc = tune_threshold(y, oof_probs[:, 1])
        print(f"OOF acc={best_acc:.4f} @thr={best_t:.3f}")
        oof_preds = np.where(oof_probs[:, 1] >= best_t, classes[1], classes[0]).astype(int)

        with open(art_dir / "threshold.json", "w") as f:
            json.dump({"threshold": float(best_t), "classes": classes}, f)
        with open(art_dir / "classes.json", "w") as f:
            json.dump(classes, f)
        with open(art_dir / "task_spec.json", "w") as f:
            json.dump(task_spec, f, default=str)

        np.save(out_dir / "oof_probs.npy", oof_probs.astype(np.float32))
        np.save(out_dir / "oof_preds.npy", oof_preds)
        with open(out_dir / "metrics.json", "w") as f:
            json.dump({"cv_score": float(best_acc), "fold_scores": fold_scores,
                       "classes": classes, "threshold": float(best_t)}, f)

    else:
        art_dir = Path(args.artifacts_dir)
        with open(art_dir / "task_spec.json") as f:
            task_spec = json.load(f)
        with open(art_dir / "classes.json") as f:
            classes = json.load(f)
        with open(art_dir / "threshold.json") as f:
            thr_info = json.load(f)
        threshold = thr_info["threshold"]

        X_test = load_predict_inputs(args.data_dir, task_spec)
        df_test = X_test.copy() if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test)
        full_df, num_cols, raw_cats = build_features(df_test)

        model_files = sorted([p for p in art_dir.glob("xgb_f*_s*.json")])
        if not model_files:
            raise RuntimeError(f"No model files found in {art_dir}")

        probs_sum = np.zeros(len(full_df), dtype=np.float64)
        n_models = 0
        for mf in model_files:
            meta_path = mf.with_name(mf.stem + "_meta.json")
            if not meta_path.exists():
                continue
            with open(meta_path) as f:
                meta = json.load(f)
            best_it = meta["best_it"]
            feat_cols = meta["feat_cols"]
            te_cols = meta["te_cols"]
            cat_cats = meta["cat_categories"]
            te_info = meta["te"]

            te_df = full_df.copy()
            for c in te_cols:
                enc = pd.Series(te_info[c]["encoder_vals"],
                                index=te_info[c]["encoder_keys"], dtype=float)
                gm = float(te_info[c]["global_mean"])
                vals = te_df[c].fillna("__MISSING__").astype(str)
                te_df[f"te_{c}"] = vals.map(enc).fillna(gm).astype(float).values

            for c in raw_cats:
                cats = cat_cats[c]
                te_df[c] = pd.Categorical(
                    te_df[c].fillna("__MISSING__").astype(str),
                    categories=pd.Index(cats)
                )

            X_te = te_df[feat_cols]
            dtest = xgb.DMatrix(X_te, enable_categorical=True)
            bst = xgb.Booster(); bst.load_model(str(mf))
            nthr = best_it if best_it else bst.num_boosted_rounds()
            p = bst.predict(dtest, iteration_range=(0, nthr))
            probs_sum += p; n_models += 1

        if n_models == 0:
            raise RuntimeError("No usable models with meta found.")
        probs_accept = (probs_sum / n_models).astype(np.float32)
        probs = np.stack([1.0 - probs_accept, probs_accept], axis=1).astype(np.float32)
        preds = np.where(probs_accept >= threshold, classes[1], classes[0]).astype(int)

        save_prediction_bundle(str(out_dir), preds, probs, classes)


if __name__ == "__main__":
    main()