import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from catboost import CatBoostClassifier, Pool
from superagent.runtime_utils import (
    load_dev_dataset,
    load_predict_inputs,
    save_prediction_bundle,
)

# ---------------------------------------------------------------------------
# Feature engineering (label-free)
# ---------------------------------------------------------------------------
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
    "age": None,
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    out = pd.DataFrame(index=df.index)

    # temperature numeric
    out["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
    out["age"] = pd.to_numeric(df["age"], errors="coerce")

    # time hour
    tmap = {"7AM": 7, "10AM": 10, "2PM": 14, "6PM": 18, "10PM": 22}
    hour = df["time"].map(tmap).astype(float)
    out["hour"] = hour
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    # expiration hours
    emap = {"2h": 2, "1d": 24}
    out["exp_hours"] = df["expiration"].map(emap).astype(float)

    # ordinal frequencies / income
    for col, mapping in FREQ_ORDINAL.items():
        if mapping is None:
            continue
        out[f"{col}_ord"] = df[col].map(mapping).astype(float)

    # binary flags
    for c in ["toCoupon_GEQ15min", "toCoupon_GEQ25min", "direction_same", "direction_opp", "has_children"]:
        out[c] = pd.to_numeric(df[c], errors="coerce")
    out["dist_flag"] = out["toCoupon_GEQ15min"].fillna(0) * 2 + out["toCoupon_GEQ25min"].fillna(0)
    out["dir_code"] = out["direction_same"].fillna(0) * 1 + out["direction_opp"].fillna(0) * 2

    # categorical strings (with missing category)
    cat_cols = ["coupon", "time", "expiration", "gender", "maritalStatus", "education",
                "occupation", "income", "Bar", "CoffeeHouse", "CarryAway",
                "RestaurantLessThan20", "Restaurant20To50"]
    for c in cat_cols:
        out[c] = df[c].fillna("__NA__").astype(str)

    # frequency encodings
    for c in ["coupon", "occupation", "income", "maritalStatus"]:
        out[f"{c}_freq"] = df[c].fillna("__NA__").map(df[c].fillna("__NA__").value_counts()).astype(float)

    # 2-way interactions (as categorical strings)
    out["coupon_x_exp"] = out["coupon"] + "|" + out["expiration"]
    out["time_x_coupon"] = out["time"] + "|" + out["coupon"]
    out["occ_x_income"] = out["occupation"] + "|" + out["income"]
    out["edu_x_occ"] = out["education"] + "|" + out["occupation"]
    out["marital_x_children"] = out["maritalStatus"] + "|" + df["has_children"].fillna("__NA__").astype(str)
    out["dir_x_coupon"] = out["dir_code"].astype(int).astype(str) + "|" + out["coupon"]
    freq_bucket = out["Bar_ord"].fillna(-1).astype(int).astype(str) + out["CoffeeHouse_ord"].fillna(-1).astype(int).astype(str)
    out["freq_cross"] = freq_bucket

    cat_features = cat_cols + ["coupon_x_exp", "time_x_coupon", "occ_x_income",
                                "edu_x_occ", "marital_x_children", "dir_x_coupon", "freq_cross"]
    for c in cat_features:
        out[c] = out[c].astype(str).astype(object)
    return out, cat_features


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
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

    oof_probs = np.zeros((len(y), len(classes)), dtype=np.float32)
    fold_scores = []
    fold_ids = np.unique(folds)

    for fold in fold_ids:
        tr = folds != fold
        va = folds == fold
        Xtr, Xva = feats[tr], feats[va]
        ytr, yva = y_idx[tr], y_idx[va]

        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Accuracy",
            iterations=2000,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=3.0,
            cat_features=cat_features,
            max_ctr_complexity=4,
            one_hot_max_size=8,
            random_seed=args.seed + int(fold),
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
        proba = model.predict_proba(Pool(Xva, cat_features=cat_features))[:, 1]
        oof_probs[va, 0] = 1.0 - proba
        oof_probs[va, 1] = proba
        preds = (proba >= 0.5).astype(int)
        acc = accuracy_score(yva, preds)
        fold_scores.append(float(acc))
        model.save_model(str(art_dir / f"fold_{fold}.cbm"))
        model.save_model(str(art_dir / f"fold_{fold}.cbm"))
        print(f"fold {fold}: acc={acc:.4f}")

    # threshold tuning on OOF
    best_thr, best_score = 0.5, -1.0
    for thr in np.linspace(0.3, 0.7, 41):
        preds = (oof_probs[:, 1] >= thr).astype(int)
        s = accuracy_score(y_idx, preds)
        if s > best_score:
            best_score, best_thr = s, thr
    oof_preds = np.array([classes[i] for i in (oof_probs[:, 1] >= best_thr).astype(int)])
    print(f"best thr={best_thr:.3f} oof acc={best_score:.4f}")

    np.save(out_dir / "oof_probs.npy", oof_probs.astype(np.float32))
    np.save(out_dir / "oof_preds.npy", oof_preds.astype(np.float64))
    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"cv_score": float(best_score), "fold_scores": fold_scores,
                   "classes": classes, "threshold": float(best_thr)}, f)
    with open(art_dir / "classes.json", "w") as f:
        json.dump(classes, f)
    with open(art_dir / "task_spec.json", "w") as f:
        json.dump(splits["task_spec"], f)
    with open(art_dir / "threshold.json", "w") as f:
        json.dump({"threshold": float(best_thr)}, f)


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
def predict(args):
    art_dir = Path(args.artifacts_dir)
    with open(art_dir / "task_spec.json") as f:
        task_spec = json.load(f)
    with open(art_dir / "classes.json") as f:
        classes = json.load(f)
    thr = 0.5
    thr_path = art_dir / "threshold.json"
    if thr_path.exists():
        with open(thr_path) as f:
            thr = json.load(f)["threshold"]

    X_test = load_predict_inputs(args.data_dir, task_spec)
    df = X_test.reset_index(drop=True) if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test, task_spec["feature_names"])
    feats, cat_features = build_features(df)
    feats = feats.reset_index(drop=True)

    fold_files = sorted(art_dir.glob("fold_*.cbm"))
    probs = np.zeros(len(feats), dtype=np.float64)
    for fp in fold_files:
        m = CatBoostClassifier()
        m.load_model(str(fp))
        probs += m.predict_proba(Pool(feats, cat_features=cat_features))[:, 1]
    probs /= max(len(fold_files), 1)

    proba2 = np.stack([1.0 - probs, probs], axis=1).astype(np.float32)
    idx = (probs >= thr).astype(int)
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