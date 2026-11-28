import argparse, json, os, re, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from superagent.runtime_utils import (
    load_dev_dataset, load_predict_inputs, save_prediction_bundle, pick_best_device,
)

try:
    import lightgbm as lgb
except Exception:
    lgb = None

ENC_NAME = "BAAI/bge-base-en-v1.5"
FALLBACK = "sentence-transformers/all-mpnet-base-v2"

_STOP = set("a an the and or of to in on for with is are was were be been it its this that i you he she we they my your his her".split())

def _style(a, b):
    def f(s):
        t = s.lower().split()
        return [len(s), len(t), sum(c.isdigit() for c in s), s.count("?"), s.count("!"),
                sum(c.isupper() for c in s)/max(1,len(s)), s.count('"'),
                sum(c.isdigit() for c in s)/max(1,len(s)),
                sum(w in {"you","your","we","our","i","my"} for w in t),
                sum(w in {"how","why","what","when","who","this","that","these"} for w in t),
                1.0 if any(c.isdigit() for c in s) else 0.0,
                1.0 if s.strip().endswith("?") else 0.0]
    fa, fb = np.array(f(a), dtype=np.float32), np.array(f(b), dtype=np.float32)
    ta = set(re.findall(r"\w+", a.lower())); tb = set(re.findall(r"\w+", b.lower()))
    inter = len(ta & tb); union = max(1, len(ta | tb))
    jac = inter/union
    # shared rare-ish tokens: non stopwords
    rare_shared = len((ta & tb) - _STOP) / max(1, len((ta | tb) - _STOP))
    extra = np.array([jac, rare_shared, fa[0]/max(1.,fb[0]), (fa[0]-fb[0])/ (fa[0]+fb[0]+1e-3)], dtype=np.float32)
    return np.concatenate([fa - fb, np.abs(fa - fb), fa * fb, extra])

def _load_encoder():
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = None; mdl = None
    for name in [ENC_NAME, FALLBACK]:
        try:
            tok = AutoTokenizer.from_pretrained(name)
            mdl = AutoModel.from_pretrained(name)
            break
        except Exception:
            continue
    if mdl is None:
        raise RuntimeError("Could not load encoder")
    return tok, mdl

def _embed(texts, tok, mdl, device, batch=32, max_len=128):
    import torch
    mdl.eval(); mdl.to(device)
    outs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            chunk = texts[i:i+batch]
            enc = tok(chunk, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type=="cuda" else torch.no_grad():
                o = mdl(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            e = (o.float() * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
            e = torch.nn.functional.normalize(e, p=2, dim=1)
            outs.append(e.cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)

def _pair_feats(eA, eB, A, B):
    diff = eA - eB; adiff = np.abs(diff); prod = eA * eB
    cos = np.sum(eA*eB, axis=1, keepdims=True)
    l2 = np.sqrt(np.sum(diff*diff, axis=1, keepdims=True))
    style = np.stack([_style(a, b) for a, b in zip(A, B)])
    return np.concatenate([diff, adiff, prod, cos, l2, style], axis=1).astype(np.float32)

def _extract(df, a_col, b_col):
    import torch
    tok, mdl = _load_encoder()
    device = torch.device(pick_best_device())
    A = df[a_col].fillna("").astype(str).tolist()
    B = df[b_col].fillna("").astype(str).tolist()
    eA = _embed(A, tok, mdl, device)
    eB = _embed(B, tok, mdl, device)
    del mdl; tok = None
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return _pair_feats(eA, eB, A, B)

def _fit_predict(X_tr, y_tr, X_va, seeds=(0,1,2)):
    probs = []
    # LogisticRegression (standardized)
    sc = StandardScaler().fit(X_tr)
    lr = LogisticRegression(C=0.3, max_iter=300, class_weight="balanced", n_jobs=-1)
    lr.fit(sc.transform(X_tr), y_tr)
    p_lr = lr.predict_proba(sc.transform(X_va))[:, 1]
    probs.append(p_lr)
    if lgb is not None:
        for s in seeds:
            m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                subsample=0.9, colsample_bytree=0.6, reg_lambda=1.0, n_jobs=8, random_state=s, verbosity=-1)
            m.fit(X_tr, y_tr)
            probs.append(m.predict_proba(X_va)[:, 1])
    return np.mean(probs, axis=0)

def train(args):
    t0 = time.time()
    X, y, folds, splits = load_dev_dataset(args.dev_dir)
    classes = list(splits["classes"])
    ts = splits["task_spec"]
    a_col, b_col = ts["features"][0], ts["features"][1]
    df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    y_int = np.asarray([classes.index(v) for v in y], dtype=np.int64)
    folds = np.asarray(folds)

    feats = _extract(df, a_col, b_col)
    print("features", feats.shape, "time", time.time()-t0)

    oof = np.zeros((len(y), len(classes)), dtype=np.float32)
    fold_scores = []
    out = Path(args.out_dir); art = out / "model_artifacts"; art.mkdir(parents=True, exist_ok=True)
    for f in sorted(np.unique(folds)):
        tr = folds != f; va = folds == f
        p1 = _fit_predict(feats[tr], y_int[tr], feats[va])
        oof[va, 1] = p1; oof[va, 0] = 1 - p1
        acc = accuracy_score(y_int[va], (p1 > 0.5).astype(int))
        fold_scores.append(float(acc))
        print(f"fold {f} acc {acc:.4f} t={time.time()-t0:.1f}s")

    oof_preds = np.asarray([classes[i] for i in oof.argmax(1)])
    cv = float(np.mean(fold_scores))
    np.save(out / "oof_probs.npy", oof)
    np.save(out / "oof_preds.npy", oof_preds)
    (out / "metrics.json").write_text(json.dumps({"cv_score": cv, "fold_scores": fold_scores, "classes": classes}))
    (art / "classes.json").write_text(json.dumps(classes))
    (art / "task_spec.json").write_text(json.dumps(ts))
    np.save(art / "train_feats.npy", feats)
    np.save(art / "train_y.npy", y_int)
    print("CV", cv)

def predict(args):
    art = Path(args.artifacts_dir)
    ts = json.loads((art / "task_spec.json").read_text())
    classes = json.loads((art / "classes.json").read_text())
    X_test = load_predict_inputs(args.data_dir, ts)
    df = X_test if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test)
    a_col, b_col = ts["features"][0], ts["features"][1]
    feats_te = _extract(df, a_col, b_col)
    feats_tr = np.load(art / "train_feats.npy")
    y_tr = np.load(art / "train_y.npy")
    p1 = _fit_predict(feats_tr, y_tr, feats_te)
    probs = np.stack([1 - p1, p1], axis=1).astype(np.float32)
    preds = np.asarray([classes[i] for i in probs.argmax(1)])
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    save_prediction_bundle(args.out_dir, preds, probs, classes)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["train", "predict"])
    p.add_argument("--dev-dir"); p.add_argument("--data-dir")
    p.add_argument("--artifacts-dir"); p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.mode == "train":
        train(args)
    else:
        predict(args)

if __name__ == "__main__":
    main()