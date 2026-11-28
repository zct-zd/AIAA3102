import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from catboost import CatBoostClassifier, Pool
import xgboost as xgb

from superagent.runtime_utils import (
    load_dev_dataset,
    load_predict_inputs,
    save_prediction_bundle,
)

SEEDS_CB = [0, 1, 2]
SEEDS_XGB = [0, 1]

FREQ_ORDINAL = {
    "Bar": {"never": 0, "less1": 1, "1~3": 2, "4~8": 3, "gt8": 4},
    "CoffeeHouse": {"never": 0, "less1": 1, "1~3": 2, "4~8": 3, "gt8": 4},
    "CarryAway": {"never": 0, "less1": 1, "1~3": 2, "4~8": 3, "gt8": 4},
    "RestaurantLessThan20": {"never": 0, "less1": 1, "1~3": 2, "4~8": 3, "gt8": 4},
    "Restaurant20To50": {"never": 0, "less1": 1, "1~3": 2, "4~8": 3, "gt8": 4},
    "income": {
        "Less than $12500": 0, "$12500 - $24999": 1, "$25000 - $37499": 2,
        "$37500 - $49999": 3, "$50000 - $62499": 4, "$62500 - $74999": 5,
        "$75000 - $87499": 6, "$87500 - $99999": 7, "$100000 or More": 8,
    },
}


def build_features(df: pd.DataFrame):
    df = df.copy()
    out = pd.DataFrame(index=df.index)

    out["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
    out["age"] = pd.to_numeric(df["age"], errors="coerce")

    tmap = {"7AM": 7, "10AM": 10, "2PM": 14, "6PM": 18, "10PM": 22}
    hour = df["time"].astype(str).map(tmap).astype(float)
    out["hour"] = hour
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    emap = {"2h": 2, "1d": 24}
    out["exp_hours"] = df["expiration"].astype(str).map(emap).astype(float)

    for col, mapping in FREQ_ORDINAL.items():
        out[f"{col}_ord"] = df[col].astype(str).map(mapping).astype(float)

    for c in ["toCoupon_GEQ15min", "toCoupon_GEQ25min", "direction_same", "direction_opp", "has_children"]:
        out[c] = pd.to_numeric(df[c], errors="coerce")
    out["dist_flag"] = out["toCoupon_GEQ15min"].fillna(0) * 2 + out["toCoupon_GEQ25min"].fillna(0)
    out["dir_code"] = out["direction_same"].fillna(0) * 1 + out["direction_opp"].fillna(0) * 2

    cat_cols = ["coupon", "time", "expiration", "gender", "maritalStatus", "education",
                "occupation", "income", "Bar", "CoffeeHouse", "CarryAway",
                "RestaurantLessThan20", "Restaurant20To50"]
    for c in cat_cols:
        out[c] = df[c].fillna("__NA__").astype(str)

    for c in ["coupon", "occupation", "income", "maritalStatus", "education"]:
        out[f"{c}_freq"] = df[c].fillna("__NA__").astype(str).map(
            df[c].fillna("__NA__").astype(str).value_counts()).astype(float)

    out["coupon_x_exp"] = out["coupon"] + "|" + out["expiration"]
    out["time_x_coupon"] = out["time"] + "|" + out["coupon"]
    out["time_x_exp"] = out["time"] + "|" + out["expiration"]
    out["occ_x_income"] = out["occupation"] + "|" + out["income"]
    out["edu_x_occ"] = out["education"] + "|" + out["occupation"]
    out["marital_x_children"] = out["maritalStatus"] + "|" + df["has_children"].fillna("__NA__").astype(str)
    out["dir_x_coupon"] = out["dir_code"].astype(int).astype(str) + "|" + out["coupon"]
    out["gender_x_coupon"] = out["gender"] + "|" + out["coupon"]
    freq_bucket = out["Bar_ord"].fillna(-1).astype(int).astype(str) + "_" + out["CoffeeHouse_ord"].fillna(-1).astype(int).astype(str)
    out["freq_cross"] = freq_bucket

    cat_features = cat_cols + ["coupon_x_exp", "time_x_coupon", "time_x_exp", "occ_x_income",
                               "edu_x_occ", "marital_x_children", "dir_x_coupon",
                               "gender_x_coupon", "freq_cross"]
    for c in cat_features:
        out[c] = out[c].astype(str).astype(object)
    return out, cat_features


def to_xgb_frame(df: pd.DataFrame, cat_features, cats):
    out = pd.DataFrame(index=df.index)
    for c in df.columns:
        if c in cat_features:
            out[c] = pd.Categorical(df[c].astype(str), categories=pd.Index(cats[c]))
        else:
            out[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
    return out


def train(args):
    X, y, folds, splits = load_dev_dataset(args.dev_dir)
    classes = list(splits["classes"])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[v] for v in y])

    df = X.reset_index(drop=True) if isinstance(X, pd.DataFrame) else pd.DataFrame(X, splits["task_spec"]["feature_names"])
    feats, cat_features = build_features(df)
    feats = feats.reset_index(drop=True)

    out_dir = Path(args.out_dir)
    art_dir = out_dir / "model_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    n = len(y)
    oof_cb = np.zeros(n, dtype=np.float64)
    oof_xgb = np.zeros(n, dtype=np.float64)
    fold_scores = []
    fold_ids = np.unique(folds)

    for fold in fold_ids:
        tr = folds != fold
        va = folds == fold
        Xtr, Xva = feats[tr].reset_index(drop=True), feats[va].reset_index(drop=True)
        ytr, yva = y_idx[tr], y_idx[va]

        # ---------------- CatBoost ----------------
        cb_seed_probs = np.zeros(len(Xva), dtype=np.float64)
        for s in SEEDS_CB:
            model = CatBoostClassifier(
                loss_function="Logloss",
                eval_metric="Logloss",
                iterations=2500,
                learning_rate=0.03,
                depth=7,
                l2_leaf_reg=4.0,
                cat_features=cat_features,
                max_ctr_complexity=4,
                one_hot_max_size=8,
                random_seed=args.seed + int(fold) * 17 + s,
                od_type="Iter",
                od_wait=150,
                verbose=False,
                thread_count=8,
            )
            model.fit(
                Pool(Xtr, ytr, cat_features=cat_features),
                eval_set=Pool(Xva, yva, cat_features=cat_features),
                use_best_model=True,
            )
            cb_seed_probs += model.predict_proba(Pool(Xva, cat_features=cat_features))[:, 1]
            model.save_model(str(art_dir / f"fold_{fold}_s{s}.cbm"))
        cb_proba = cb_seed_probs / len(SEEDS_CB)
        oof_cb[va] = cb_proba

        # ---------------- XGBoost ----------------
        cats = {c: sorted(Xtr[c].astype(str).unique().tolist()) for c in cat_features}
        Xtr_x = to_xgb_frame(Xtr, cat_features, cats)
        Xva_x = to_xgb_frame(Xva, cat_features, cats)
        feat_order = list(Xtr_x.columns)

        xgb_seed_probs = np.zeros(len(Xva), dtype=np.float64)
        for s in SEEDS_XGB:
            dtr = xgb.DMatrix(Xtr_x, label=ytr, enable_categorical=True)
            dva = xgb.DMatrix(Xva_x, label=yva, enable_categorical=True)
            params = {
                "objective": "binary:logistic", "eval_metric": "logloss",
                "tree_method": "hist", "max_depth": 6, "learning_rate": 0.04,
                "colsample_bytree": 0.8, "subsample": 0.8, "min_child_weight": 3,
                "reg_lambda": 1.0, "reg_alpha": 0.0,
                "seed": args.seed + int(fold) * 13 + s, "nthread": 8,
                "max_cat_to_onehot": 5, "max_cat_threshold": 32,
            }
            bst = xgb.train(params, dtr, num_boost_round=2000,
                            evals=[(dva, "va")], early_stopping_rounds=60, verbose_eval=False)
            best_it = int(bst.best_iteration) + 1
            p = bst.predict(dva, iteration_range=(0, best_it))
            xgb_seed_probs += p
            fname = f"xgb_f{fold}_s{s}.json"
            bst.save_model(str(art_dir / fname))
            meta = {"best_it": best_it, "cats": cats, "feat_order": feat_order,
                    "cat_features": cat_features}
            with open(art_dir / (fname.replace(".json", "_meta.json")), "w") as fh:
                json.dump(meta, fh)
        xgb_proba = xgb_seed_probs / len(SEEDS_XGB)
        oof_xgb[va] = xgb_proba

        acc = accuracy_score(yva, (0.5 * cb_proba + 0.5 * xgb_proba >= 0.5).astype(int))
        fold_scores.append(float(acc))
        print(f"fold {fold}: blend@0.5 acc={acc:.4f} cb={accuracy_score(yva, cb_proba>=0.5):.4f} "
              f"xgb={accuracy_score(yva, xgb_proba>=0.5):.4f}")

    # ---------------- blend + threshold search on OOF ----------------
    best_w, best_thr, best_score = 0.5, 0.5, -1.0
    for w in np.linspace(0.0, 1.0, 21):
        p = w * oof_cb + (1.0 - w) * oof_xgb
        for thr in np.linspace(0.30, 0.70, 81):
            acc = accuracy_score(y_idx, (p >= thr).astype(int))
            if acc > best_score:
                best_score, best_w, best_thr = acc, float(w), float(thr)
    print(f"best blend w_cb={best_w:.2f} thr={best_thr:.3f} oof acc={best_score:.4f}")

    final_p = best_w * oof_cb + (1.0 - best_w) * oof_xgb
    oof_probs = np.zeros((n, len(classes)), dtype=np.float32)
    oof_probs[:, 0] = 1.0 - final_p
    oof_probs[:, 1] = final_p
    oof_preds = np.array([classes[i] for i in (final_p >= best_thr).astype(int)])

    np.save(out_dir / "oof_probs.npy", oof_probs.astype(np.float32))
    np.save(out_dir / "oof_preds.npy", oof_preds)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"cv_score": float(best_score), "fold_scores": fold_scores,
                   "classes": classes, "threshold": float(best_thr),
                   "blend_w_cb": float(best_w)}, f)
    with open(art_dir / "classes.json", "w") as f:
        json.dump(classes, f)
    with open(art_dir / "task_spec.json", "w") as f:
        json.dump(splits["task_spec"], f)
    with open(art_dir / "blend.json", "w") as f:
        json.dump({"w_cb": float(best_w), "threshold": float(best_thr)}, f)


def predict(args):
    art_dir = Path(args.artifacts_dir)
    with open(art_dir / "task_spec.json") as f:
        task_spec = json.load(f)
    with open(art_dir / "classes.json") as f:
        classes = json.load(f)
    with open(art_dir / "blend.json") as f:
        blend = json.load(f)
    w_cb, thr = float(blend["w_cb"]), float(blend["threshold"])

    X_test = load_predict_inputs(args.data_dir, task_spec)
    df = X_test.reset_index(drop=True) if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test, task_spec["feature_names"])
    feats, cat_features = build_features(df)
    feats = feats.reset_index(drop=True)

    # CatBoost
    cb_files = sorted(art_dir.glob("fold_*_s*.cbm"))
    if not cb_files:
        raise RuntimeError(f"No CatBoost models found in {art_dir}")
    cb_probs = np.zeros(len(feats), dtype=np.float64)
    for fp in cb_files:
        m = CatBoostClassifier()
        m.load_model(str(fp))
        cb_probs += m.predict_proba(Pool(feats, cat_features=cat_features))[:, 1]
    cb_probs /= len(cb_files)

    # XGBoost
    xgb_files = sorted(art_dir.glob("xgb_f*_s*.json"))
    xgb_probs = np.zeros(len(feats), dtype=np.float64)
    n_xgb = 0
    for fp in xgb_files:
        meta_path = fp.with_name(fp.stem + "_meta.json")
        if not meta_path.exists():
            continue
        with open(meta_path) as fh:
            meta = json.load(fh)
        cats = meta["cats"]
        feat_order = meta["feat_order"]
        Xte_x = to_xgb_frame(feats, cat_features, cats)[feat_order]
        dte = xgb.DMatrix(Xte_x, enable_categorical=True)
        bst = xgb.Booster()
        bst.load_model(str(fp))
        best_it = meta["best_it"] if meta["best_it"] else bst.num_boosted_rounds()
        xgb_probs += bst.predict(dte, iteration_range=(0, best_it))
        n_xgb += 1
    if n_xgb == 0:
        raise RuntimeError(f"No usable XGBoost models in {art_dir}")
    xgb_probs /= n_xgb

    final_p = w_cb * cb_probs + (1.0 - w_cb) * xgb_probs
    proba2 = np.stack([1.0 - final_p, final_p], axis=1).astype(np.float32)
    idx = (final_p >= thr).astype(int)
    preds = np.array([classes[i] for i in idx])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_prediction_bundle(out_dir, preds, proba2, classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "predict"])
    ap.add_argument("--dev-dir")
    ap.add_argument("--data-dir")
    ap.add_argument("--artifacts-dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.mode == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()