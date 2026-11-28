import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

from superagent.runtime_utils import load_dev_dataset, load_predict_inputs, save_prediction_bundle

ORD_MAPS = {
    "Age": {"21": 1, "26": 2, "31": 3, "36": 4, "41": 5, "46": 6, "50plus": 7, "below21": 0},
    "income": {"Less than $12500": 0, "$12500 - $24999": 1, "$25000 - $37499": 2,
               "$37500 - $49999": 3, "$50000 - $62499": 4,
               "$62500 - $74999": 5, "$75000 - $87499": 6,
               "$87500 - $99999": 7, "$100000 or More": 8},
    "Bar": {"never": 0, "less1": 1, "1~3": 2, "4~8": 3, "gt8": 4},
    "CoffeeHouse": {"never": 0, "less1": 1, "1~3": 2, "4~8": 3, "gt8": 4},
    "CarryAway": {"never": 0, "less1": 1, "1~3": 2, "4~8": 3, "gt8": 4},
    "RestaurantLessThan20": {"never": 0, "less1": 1, "1~3": 2, "4~8": 3, "gt8": 4},
    "Restaurant20To50": {"never": 0, "less1": 1, "1~3": 2, "4~8": 3, "gt8": 4},
}
TIME_MAP = {"7AM": 7, "10AM": 10, "2PM": 14, "6PM": 18, "10PM": 22}
EXP_MAP = {"2h": 2, "1d": 24}
CAT_COLS = ["coupon", "gender", "maritalStatus", "has_children", "education",
            "occupation", "time", "expiration", "temperature", "age", "income"]

CANDIDATE_FREQ_COLS = ["s_coupon", "s_occupation", "s_income", "s_gender", "s_education",
                       "s_time", "s_expiration", "s_temperature", "s_maritalStatus", "s_age",
                       "coupon_x_exp", "time_x_coupon", "occ_x_inc", "dir_combo",
                       "freq_cross", "age_x_children"]
CANDIDATE_OHE_COLS = ["s_coupon", "s_gender", "s_maritalStatus", "s_education", "s_time",
                      "s_expiration", "s_temperature", "coupon_x_exp"]
CANDIDATE_TE_COLS = ["s_occupation", "s_income", "coupon_x_exp", "time_x_coupon", "occ_x_inc"]


def _build_numeric(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    out = pd.DataFrame(index=df.index)

    def g(c):
        return df[c] if c in df.columns else pd.Series([None] * len(df), index=df.index)

    temp = pd.to_numeric(g("temperature"), errors="coerce")
    hour = g("time").map(TIME_MAP)
    exp_h = g("expiration").map(EXP_MAP)
    age_n = g("age").map(ORD_MAPS["Age"])
    inc_n = g("income").map(ORD_MAPS["income"])

    out["temp"] = temp
    out["hour"] = hour
    out["hour_sin"] = np.sin(2 * np.pi * pd.to_numeric(hour, errors="coerce") / 24)
    out["hour_cos"] = np.cos(2 * np.pi * pd.to_numeric(hour, errors="coerce") / 24)
    out["exp_h"] = exp_h
    out["age_n"] = age_n
    out["inc_n"] = inc_n

    for c in ["Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20", "Restaurant20To50"]:
        out[c] = g(c).map(ORD_MAPS[c])

    for c in ["toCoupon_GEQ5min", "toCoupon_GEQ15min", "toCoupon_GEQ25min",
              "direction_same", "direction_opp", "has_children"]:
        out[c] = pd.to_numeric(g(c), errors="coerce")
    out["has_children"] = out["has_children"].fillna(0)

    out["exp_over_hour"] = out["exp_h"] / (out["hour"] + 1)

    def s(c):
        return g(c).fillna("__MISSING__").astype(str)

    coupon_s = s("coupon"); exp_s = s("expiration"); time_s = s("time")
    occ_s = s("occupation"); inc_s = s("income")
    bar_s = s("Bar"); carry_s = s("CarryAway")
    dir_same = s("direction_same"); dir_opp = s("direction_opp")

    out["coupon_x_exp"] = coupon_s + "_" + exp_s
    out["time_x_coupon"] = time_s + "_" + coupon_s
    out["occ_x_inc"] = occ_s + "_" + inc_s
    out["dir_combo"] = dir_same + "_" + dir_opp
    out["freq_cross"] = bar_s + "_" + carry_s
    out["age_x_children"] = age_n.astype("object").astype(str) + "_" + s("has_children")

    for c in CAT_COLS:
        out["s_" + c] = s(c)

    return out


def _fit_encoder(train_df: pd.DataFrame, cols: list[str]) -> dict:
    stats = {}
    for c in cols:
        if c not in train_df.columns:
            continue
        vc = train_df[c].value_counts(normalize=True, dropna=False)
        stats[c] = vc.to_dict()
    return stats


def _apply_encoder(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c, m in stats.items():
        col = df[c] if c in df.columns else pd.Series(["__MISSING__"] * len(df), index=df.index)
        out["freq_" + c] = pd.to_numeric(col.map(m), errors="coerce").fillna(0.0).astype(float)
    return out


def _fit_ohe(train_df: pd.DataFrame, cols: list[str], top_k: int = 15) -> dict:
    spec = {}
    for c in cols:
        if c not in train_df.columns:
            continue
        vals = train_df[c].value_counts().head(top_k).index.tolist()
        spec[c] = vals
    return spec


def _apply_ohe(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    parts = []
    for c, vals in spec.items():
        col = df[c] if c in df.columns else pd.Series(["__MISSING__"] * len(df), index=df.index)
        dummies = pd.get_dummies(col, prefix=c)
        want = [f"{c}_{v}" for v in vals]
        dummies = dummies.reindex(columns=want, fill_value=0)
        parts.append(dummies.astype(float))
    if not parts:
        return pd.DataFrame(index=df.index)
    return pd.concat(parts, axis=1)


def _fit_te(train_df, y_train, col, prior_w=20.0, n_splits=5, seed=0):
    prior = float(np.mean(y_train))
    df_c = (train_df[col] if col in train_df.columns else
            pd.Series(["__MISSING__"] * len(train_df), index=train_df.index)).values
    tr_out = np.full(len(train_df), prior, dtype=float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr_idx, va_idx in skf.split(np.zeros(len(y_train)), y_train):
        m = pd.Series(y_train[tr_idx]).groupby(pd.Series(df_c[tr_idx])).agg(["mean", "count"])
        te_map = ((m["mean"] * m["count"] + prior * prior_w) / (m["count"] + prior_w)).to_dict()
        tr_out[va_idx] = [te_map.get(k, prior) for k in df_c[va_idx]]
    m_full = pd.Series(y_train).groupby(pd.Series(df_c)).agg(["mean", "count"])
    te_map_full = ((m_full["mean"] * m_full["count"] + prior * prior_w) /
                   (m_full["count"] + prior_w)).to_dict()
    return tr_out, te_map_full, prior


def _apply_te(df, te_map, prior, col):
    col_vals = (df[col] if col in df.columns else
                pd.Series(["__MISSING__"] * len(df), index=df.index)).values
    return np.array([te_map.get(k, prior) for k in col_vals], dtype=float)


def _fit_fold_preprocessor(tr_base: pd.DataFrame, y_tr: np.ndarray, seed: int) -> dict:
    freq_cols = [c for c in CANDIDATE_FREQ_COLS if c in tr_base.columns]
    ohe_cols = [c for c in CANDIDATE_OHE_COLS if c in tr_base.columns]
    te_cols = [c for c in CANDIDATE_TE_COLS if c in tr_base.columns]

    freq_stats = _fit_encoder(tr_base, freq_cols)
    ohe_spec = _fit_ohe(tr_base, ohe_cols)

    # Only numeric columns pass through as-is
    num_cols = [c for c in tr_base.columns
                if pd.api.types.is_numeric_dtype(tr_base[c])]

    te_maps, te_priors, te_tr_feats = {}, {}, {}
    for c in te_cols:
        tr_oof, te_map, prior = _fit_te(tr_base, y_tr, c, seed=seed)
        te_maps[c] = te_map
        te_priors[c] = prior
        te_tr_feats["te_" + c] = tr_oof

    spec = {
        "freq_stats": freq_stats,
        "ohe_spec": ohe_spec,
        "te_maps": te_maps,
        "te_priors": te_priors,
        "num_cols": num_cols,
        "te_cols": te_cols,
    }
    return spec, te_tr_feats


def _apply_fold_preprocessor(base_df: pd.DataFrame, spec: dict, te_override: dict | None = None):
    num_cols = spec["num_cols"]
    num_df = base_df[num_cols].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    freq = _apply_encoder(base_df, spec["freq_stats"]).reset_index(drop=True)
    ohe = _apply_ohe(base_df, spec["ohe_spec"]).reset_index(drop=True)

    te_series = []
    for c in spec["te_cols"]:
        if te_override is not None and ("te_" + c) in te_override:
            vals = np.asarray(te_override["te_" + c], dtype=float)
        else:
            vals = _apply_te(base_df, spec["te_maps"][c], spec["te_priors"][c], c)
        te_series.append(pd.Series(vals, name="te_" + c))
    te_df = pd.concat(te_series, axis=1) if te_series else pd.DataFrame(index=base_df.index)

    X = pd.concat([num_df, freq, ohe, te_df.reset_index(drop=True)], axis=1)
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(np.float64)
    return X


def _make_models(seed):
    et = ExtraTreesClassifier(
        n_estimators=600, max_features="sqrt", min_samples_leaf=3,
        n_jobs=8, random_state=seed,
    )
    hgb = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, max_depth=None, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=1.0, early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=30, random_state=seed,
    )
    return et, hgb


def _tune_threshold(probs, y):
    best_t, best_a = 0.5, -1.0
    for t in np.linspace(0.30, 0.70, 41):
        a = accuracy_score(y, (probs >= t).astype(int))
        if a > best_a:
            best_a, best_t = a, float(t)
    return best_t, best_a


def train(args):
    X, y, folds, splits = load_dev_dataset(args.dev_dir)
    classes = list(splits["classes"])
    y = np.asarray(y)
    y_bin = np.array([1 if c == classes[1] else 0 for c in y])
    folds = np.asarray(folds)

    base = _build_numeric(X)
    n = len(X)
    oof = np.zeros(n, dtype=np.float32)
    fold_scores = []
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    art = out_dir / "model_artifacts"; art.mkdir(parents=True, exist_ok=True)

    import joblib
    unique_folds = sorted(np.unique(folds))
    for f in unique_folds:
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        tr_base = base.iloc[tr_idx].reset_index(drop=True)
        va_base = base.iloc[va_idx].reset_index(drop=True)
        y_tr = y_bin[tr_idx]; y_va = y_bin[va_idx]

        spec, te_tr_feats = _fit_fold_preprocessor(tr_base, y_tr, seed=int(args.seed) + int(f))
        Xtr = _apply_fold_preprocessor(tr_base, spec, te_override=te_tr_feats)
        Xva = _apply_fold_preprocessor(va_base, spec)

        et, hgb = _make_models(int(args.seed) + int(f))
        et.fit(Xtr.values, y_tr)
        hgb.fit(Xtr.values, y_tr)
        p = 0.5 * et.predict_proba(Xva.values)[:, 1] + 0.5 * hgb.predict_proba(Xva.values)[:, 1]
        oof[va_idx] = p.astype(np.float32)

        acc = accuracy_score(y_va, (p >= 0.5).astype(int))
        fold_scores.append(float(acc))
        print(f"[fold {f}] acc={acc:.4f} n_tr={len(tr_idx)} n_va={len(va_idx)} n_feats={Xtr.shape[1]}")

        joblib.dump({"et": et, "hgb": hgb, "preprocessor": spec},
                    art / f"fold{f}_models.joblib")

    best_t, best_acc = _tune_threshold(oof, y_bin)
    oof_preds_idx = (oof >= best_t).astype(int)
    oof_preds = np.array([classes[1] if v == 1 else classes[0] for v in oof_preds_idx])

    oof_probs = np.zeros((n, len(classes)), dtype=np.float32)
    oof_probs[:, 0] = 1.0 - oof
    oof_probs[:, 1] = oof

    np.save(out_dir / "oof_probs.npy", oof_probs.astype(np.float32))
    np.save(out_dir / "oof_preds.npy", oof_preds)
    metrics = {"cv_score": float(best_acc), "fold_scores": fold_scores,
               "classes": classes, "threshold": best_t}
    with open(out_dir / "metrics.json", "w") as fh:
        json.dump(metrics, fh)
    with open(art / "classes.json", "w") as fh:
        json.dump(classes, fh)
    with open(art / "task_spec.json", "w") as fh:
        json.dump(splits["task_spec"], fh)
    with open(art / "threshold.json", "w") as fh:
        json.dump({"threshold": best_t}, fh)
    print(f"[train] best_threshold={best_t:.3f} cv_acc={best_acc:.4f}")


def predict(args):
    import joblib
    art = Path(args.artifacts_dir)
    with open(art / "task_spec.json") as fh:
        task_spec = json.load(fh)
    with open(art / "classes.json") as fh:
        classes = json.load(fh)

    thr_path = art / "threshold.json"
    if thr_path.exists():
        with open(thr_path) as fh:
            threshold = json.load(fh)["threshold"]
    else:
        threshold = 0.5

    X_test = load_predict_inputs(args.data_dir, task_spec)
    base = _build_numeric(X_test)

    model_files = sorted(Path(art).glob("fold*_models.joblib"))
    if not model_files:
        raise RuntimeError(f"No fold models found in {art}")

    preds_prob = np.zeros(len(base), dtype=np.float64)
    for mf in model_files:
        bundle = joblib.load(mf)
        et = bundle["et"]; hgb = bundle["hgb"]; spec = bundle["preprocessor"]
        Xmat = _apply_fold_preprocessor(base, spec)
        nf = et.n_features_in_
        if Xmat.shape[1] != nf:
            if Xmat.shape[1] < nf:
                pad = np.zeros((Xmat.shape[0], nf - Xmat.shape[1]))
                Xv = np.hstack([Xmat.values, pad])
            else:
                Xv = Xmat.values[:, :nf]
        else:
            Xv = Xmat.values
        with np.errstate(all="ignore"):
            p = 0.5 * et.predict_proba(Xv)[:, 1] + 0.5 * hgb.predict_proba(Xv)[:, 1]
        preds_prob += p
    preds_prob /= len(model_files)

    pred_idx = (preds_prob >= threshold).astype(int)
    preds = np.array([classes[1] if v == 1 else classes[0] for v in pred_idx])
    probs = np.zeros((len(preds), len(classes)), dtype=np.float32)
    probs[:, 0] = 1.0 - preds_prob
    probs[:, 1] = preds_prob

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    save_prediction_bundle(str(out_dir), preds, probs, classes)
    print(f"[predict] n={len(preds)} pos_rate={pred_idx.mean():.4f} threshold={threshold:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "predict"])
    ap.add_argument("--dev-dir", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--artifacts-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.mode == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()