"""Comprehensive unit & end-to-end tests for SuperAgent v2.0 (mocked LLM, real workers)."""
import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from superagent import v2_llm
from superagent.audit import ROOT, Journal
from superagent.planner import BudgetStop
from superagent.runner import main
from superagent.v2_ingest import is_test_entry, prepare_dev_workspace
from superagent.v2_report import audit_v2
from superagent.v2_sandbox import check_code_safety


TABULAR_SOLUTION_LOGISTIC = '''import argparse, json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from superagent.runtime_utils import compute_metric, encode_labels, save_prediction_bundle, set_seed

def load_xy(dev_dir, spec):
    X = np.load(dev_dir / spec["train_features_path"], allow_pickle=True)
    y = np.load(dev_dir / spec["train_labels_path"], allow_pickle=False)
    if spec.get("val_features_path") and (dev_dir / spec["val_features_path"]).exists():
        Xv = np.load(dev_dir / spec["val_features_path"], allow_pickle=True)
        yv = np.load(dev_dir / spec["val_labels_path"], allow_pickle=False)
        X = np.concatenate([X, Xv], axis=0)
        y = np.concatenate([y, yv], axis=0)
    return X, y

def to_df(X):
    df = pd.DataFrame(X)
    for c in df.columns:
        num = pd.to_numeric(df[c], errors="coerce")
        if num.notna().sum() == df[c].notna().sum() and df[c].notna().any():
            df[c] = num.astype(float)
        else:
            df[c] = df[c].map(lambda v: "__MISSING__" if pd.isna(v) else str(v))
    return df

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True)
    p.add_argument("--dev-dir")
    p.add_argument("--data-dir")
    p.add_argument("--artifacts-dir")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=3102)
    a = p.parse_args()
    set_seed(a.seed)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    if a.mode == "train":
        dev = Path(a.dev_dir)
        splits = json.loads((dev / "splits.json").read_text())
        spec = splits["task_spec"]; classes = splits["classes"]
        folds = np.load(dev / splits["folds_file"], allow_pickle=False)
        X_raw, y_raw = load_xy(dev, spec)
        X = to_df(X_raw); y_idx, _ = encode_labels(y_raw, classes=classes)
        oof = np.zeros((len(y_idx), len(classes)), dtype=np.float32)
        art = out / "model_artifacts"; art.mkdir(exist_ok=True)
        fold_scores = []
        for f in sorted(set(folds.tolist())):
            tr, va = folds != f, folds == f
            num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
            cat_cols = [c for c in X.columns if c not in num_cols]
            pre = ColumnTransformer([
                ("n", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("c", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ])
            clf = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=500, C={C_VAL}))])
            clf.fit(X.iloc[tr], y_idx[tr])
            probs = clf.predict_proba(X.iloc[va])
            oof[va] = probs
            fold_scores.append(compute_metric(y_idx[va], y_prob=probs, metric=splits["metric"]))
            joblib.dump(clf, art / f"fold_{f}.joblib")
        (art / "classes.json").write_text(json.dumps(classes))
        np.save(out / "oof_probs.npy", oof, allow_pickle=False)
        preds = np.asarray([classes[i] for i in np.argmax(oof, axis=1)])
        np.save(out / "oof_preds.npy", preds, allow_pickle=False)
        (out / "metrics.json").write_text(json.dumps({"cv_score": float(np.mean(fold_scores)), "fold_scores": fold_scores, "classes": classes}))
    else:
        art = Path(a.artifacts_dir)
        classes = json.loads((art / "classes.json").read_text())
        npy = sorted(Path(a.data_dir).glob("*.npy"))[0]
        X = to_df(np.load(npy, allow_pickle=True))
        models = [joblib.load(p) for p in sorted(art.glob("fold_*.joblib"))]
        probs = np.mean([m.predict_proba(X) for m in models], axis=0).astype(np.float32)
        preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
        save_prediction_bundle(out, preds, probs, classes)

if __name__ == "__main__":
    main()
'''

TABULAR_SOLUTION_RF = TABULAR_SOLUTION_LOGISTIC.replace(
    "LogisticRegression(max_iter=500, C={C_VAL})",
    "ExtraTreesClassifier(n_estimators=40, random_state=a.seed)"
).replace(
    "from sklearn.linear_model import LogisticRegression",
    "from sklearn.ensemble import ExtraTreesClassifier"
)

ENSEMBLE_TEMPLATE = '''import argparse, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from superagent.runtime_utils import compute_metric, encode_labels, save_prediction_bundle

MEMBERS = {MEMBERS_JSON}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True)
    p.add_argument("--dev-dir")
    p.add_argument("--data-dir")
    p.add_argument("--artifacts-dir")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=3102)
    a = p.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    if a.mode == "train":
        dev = Path(a.dev_dir)
        splits = json.loads((dev / "splits.json").read_text())
        classes = splits["classes"]
        folds = np.load(dev / splits["folds_file"], allow_pickle=False)
        y_raw = np.load(dev / splits["targets_file"], allow_pickle=False)
        y_idx, _ = encode_labels(y_raw, classes=classes)
        base = Path(__file__).resolve().parent / "model_artifacts" / "members"
        member_oofs = [np.load(base / mid / "oof_probs.npy", allow_pickle=False) for mid in MEMBERS]
        X_meta = np.hstack(member_oofs)
        oof = np.zeros((len(y_idx), len(classes)), dtype=np.float32)
        for f in sorted(set(folds.tolist())):
            tr, va = folds != f, folds == f
            meta = LogisticRegression(max_iter=300).fit(X_meta[tr], y_idx[tr])
            oof[va] = meta.predict_proba(X_meta[va])
        art = out / "model_artifacts"; art.mkdir(exist_ok=True)
        (art / "classes.json").write_text(json.dumps(classes))
        weights = [1.0 / len(MEMBERS)] * len(MEMBERS)
        (art / "weights.json").write_text(json.dumps(weights))
        np.save(out / "oof_probs.npy", oof, allow_pickle=False)
        preds = np.asarray([classes[i] for i in np.argmax(oof, axis=1)])
        np.save(out / "oof_preds.npy", preds, allow_pickle=False)
        score = compute_metric(y_idx, y_prob=oof, metric=splits["metric"])
        (out / "metrics.json").write_text(json.dumps({"cv_score": score, "classes": classes}))
    else:
        art = Path(a.artifacts_dir)
        classes = json.loads((art / "classes.json").read_text())
        weights = json.loads((art / "weights.json").read_text())
        probs_list = []
        with tempfile.TemporaryDirectory() as td:
            for mid in MEMBERS:
                mdir = art / "members" / mid
                mout = Path(td) / mid
                subprocess.run([
                    sys.executable, str(mdir / "solution.py"),
                    "--mode", "predict", "--data-dir", str(a.data_dir),
                    "--artifacts-dir", str(mdir / "model_artifacts"), "--out-dir", str(mout),
                ], check=True)
                probs_list.append(np.load(mout / "probs.npy", allow_pickle=False))
        probs = sum(w * pr for w, pr in zip(weights, probs_list)).astype(np.float32)
        preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
        save_prediction_bundle(out, preds, probs, classes)

if __name__ == "__main__":
    main()
'''

TEXT_PAIR_SOLUTION = '''import argparse, json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from superagent.runtime_utils import compute_metric, encode_labels, save_prediction_bundle, set_seed

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True)
    p.add_argument("--dev-dir"); p.add_argument("--data-dir"); p.add_argument("--artifacts-dir")
    p.add_argument("--out-dir", required=True); p.add_argument("--seed", type=int, default=3102)
    a = p.parse_args(); set_seed(a.seed)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    if a.mode == "train":
        dev = Path(a.dev_dir)
        splits = json.loads((dev / "splits.json").read_text())
        spec = splits["task_spec"]; classes = splits["classes"]
        folds = np.load(dev / splits["folds_file"], allow_pickle=False)
        dfs = [pd.read_csv(dev / spec["train_path"])]
        if spec.get("val_path") and (dev / spec["val_path"]).exists():
            dfs.append(pd.read_csv(dev / spec["val_path"]))
        df = pd.concat(dfs, ignore_index=True)
        f1, f2 = spec["features"]
        y_idx, _ = encode_labels(df[spec["target"]].to_numpy(), classes=classes)
        oof = np.zeros((len(df), len(classes)), dtype=np.float32)
        art = out / "model_artifacts"; art.mkdir(exist_ok=True)
        for f in sorted(set(folds.tolist())):
            tr, va = folds != f, folds == f
            vec = TfidfVectorizer(min_df=1).fit(pd.concat([df.loc[tr, f1], df.loc[tr, f2]]).astype(str))
            Xtr = vec.transform(df.loc[tr, f1].astype(str)) - vec.transform(df.loc[tr, f2].astype(str))
            Xva = vec.transform(df.loc[va, f1].astype(str)) - vec.transform(df.loc[va, f2].astype(str))
            clf = LogisticRegression(fit_intercept=False, max_iter=300).fit(Xtr, y_idx[tr])
            oof[va] = clf.predict_proba(Xva)
            joblib.dump((vec, clf), art / f"fold_{f}.joblib")
        (art / "classes.json").write_text(json.dumps(classes))
        (art / "features.json").write_text(json.dumps([f1, f2]))
        np.save(out / "oof_probs.npy", oof, allow_pickle=False)
        preds = np.asarray([classes[i] for i in np.argmax(oof, axis=1)])
        np.save(out / "oof_preds.npy", preds, allow_pickle=False)
        (out / "metrics.json").write_text(json.dumps({"cv_score": compute_metric(y_idx, y_prob=oof, metric=splits["metric"])}))
    else:
        art = Path(a.artifacts_dir)
        classes = json.loads((art / "classes.json").read_text())
        f1, f2 = json.loads((art / "features.json").read_text())
        csv_p = sorted(Path(a.data_dir).glob("*.csv"))[0]
        df = pd.read_csv(csv_p)
        probs_all = []
        for pth in sorted(art.glob("fold_*.joblib")):
            vec, clf = joblib.load(pth)
            X = vec.transform(df[f1].astype(str)) - vec.transform(df[f2].astype(str))
            probs_all.append(clf.predict_proba(X))
        probs = np.mean(probs_all, axis=0).astype(np.float32)
        preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
        save_prediction_bundle(out, preds, probs, classes)

if __name__ == "__main__":
    main()
'''

IMAGE_FOLDER_SOLUTION = '''import argparse, json
from pathlib import Path
import joblib, numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from superagent.runtime_utils import compute_metric, encode_labels, save_prediction_bundle, set_seed

def featurize(paths):
    feats = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((8, 8))
        arr = np.asarray(im, dtype=np.float32).ravel() / 255.0
        feats.append(arr)
    return np.stack(feats)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True)
    p.add_argument("--dev-dir"); p.add_argument("--data-dir"); p.add_argument("--artifacts-dir")
    p.add_argument("--out-dir", required=True); p.add_argument("--seed", type=int, default=3102)
    a = p.parse_args(); set_seed(a.seed)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    if a.mode == "train":
        dev = Path(a.dev_dir)
        splits = json.loads((dev / "splits.json").read_text())
        classes = splits["classes"]
        folds = np.load(dev / splits["folds_file"], allow_pickle=False)
        y_raw = np.load(dev / splits["targets_file"], allow_pickle=False)
        y_idx, _ = encode_labels(y_raw, classes=classes)
        paths = [dev / r["rel_path"] for r in splits["image_records"]]
        X = featurize(paths)
        oof = np.zeros((len(y_idx), len(classes)), dtype=np.float32)
        art = out / "model_artifacts"; art.mkdir(exist_ok=True)
        for f in sorted(set(folds.tolist())):
            tr, va = folds != f, folds == f
            clf = LogisticRegression(max_iter=300).fit(X[tr], y_idx[tr])
            oof[va] = clf.predict_proba(X[va])
            joblib.dump(clf, art / f"fold_{f}.joblib")
        (art / "classes.json").write_text(json.dumps(classes))
        np.save(out / "oof_probs.npy", oof, allow_pickle=False)
        preds = np.asarray([classes[i] for i in np.argmax(oof, axis=1)])
        np.save(out / "oof_preds.npy", preds, allow_pickle=False)
        (out / "metrics.json").write_text(json.dumps({"cv_score": compute_metric(y_idx, y_prob=oof, metric=splits["metric"])}))
    else:
        art = Path(a.artifacts_dir)
        classes = json.loads((art / "classes.json").read_text())
        recs = sorted(json.loads((Path(a.data_dir) / "test_files.json").read_text()), key=lambda r: r["row_index"])
        X = featurize([Path(a.data_dir) / r["rel_path"] for r in recs])
        models = [joblib.load(pth) for pth in sorted(art.glob("fold_*.joblib"))]
        probs = np.mean([m.predict_proba(X) for m in models], axis=0).astype(np.float32)
        preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
        save_prediction_bundle(out, preds, probs, classes)

if __name__ == "__main__":
    main()
'''


def _install_mock_llm(monkeypatch, tmp_path, handler):
    import superagent.v2_search as vs
    monkeypatch.setattr(vs, "ROOT", ROOT)
    (tmp_path / "configs").mkdir(exist_ok=True)
    prov_src = ROOT / "configs/provider.v2_pro.json"
    (tmp_path / "configs/provider.v2_pro.json").write_text(prov_src.read_text())
    monkeypatch.setenv("SUPERAGENT_API_KEY", "unit-test-secret-do-not-leak")
    orig_init = v2_llm.AuditedLLMClient.__init__

    def patched_init(self, config, journal, ledger_path, budget_limit_rmb=Decimal("20")):
        return orig_init(self, config, journal, tmp_path / ".budget" / Path(ledger_path).name, budget_limit_rmb)

    monkeypatch.setattr(v2_llm.AuditedLLMClient, "__init__", patched_init)

    call_idx = {"n": 0}

    class FakeResp:
        def __init__(self, model_name, payload):
            self.model_name = model_name
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "model": self.model_name,
                "usage": {"prompt_tokens": 500, "completion_tokens": 250, "total_tokens": 750},
                "choices": [{"message": {"content": json.dumps(self.payload)}}],
            }

        def iter_lines(self, decode_unicode=True):
            lines = [
                f'data: {json.dumps({"id": "cmpl-test", "model": self.model_name, "choices": [{"index": 0, "delta": {"content": json.dumps(self.payload)}, "finish_reason": "stop"}]})}',
                f'data: {json.dumps({"id": "cmpl-test", "model": self.model_name, "choices": [], "usage": {"prompt_tokens": 500, "completion_tokens": 250, "total_tokens": 750}})}',
                'data: [DONE]',
            ]
            return lines if decode_unicode else [l.encode("utf-8") for l in lines]

    def fake_post(url, headers=None, json=None, **kwargs):
        idx = call_idx["n"]
        call_idx["n"] += 1
        raw_content = json["messages"][-1]["content"]
        try:
            user_msg = json_module_loads(raw_content)
        except ValueError:
            user_msg = {}
        return FakeResp(json["model"], handler(idx, json["messages"][0]["content"], user_msg))

    import json as _json
    json_module_loads = _json.loads
    monkeypatch.setattr(v2_llm.requests, "post", fake_post)


def test_v2_tabular_npy_solve_debug_ensemble_evaluate_and_predict(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    X_all = np.empty((90, 3), dtype=object)
    y_all = np.array([0, 1] * 45)
    for i in range(90):
        X_all[i, 0] = None if i % 9 == 0 else float(rng.normal() + (1.5 if y_all[i] == 1 else -1.5))
        X_all[i, 1] = "yes" if y_all[i] == 1 else "no"
        X_all[i, 2] = None if i % 7 == 0 else ("A" if i % 2 == 0 else "B")

    tdir = tmp_path / "tab_task"; tdir.mkdir()
    np.save(tdir / "C_train.npy", X_all[:50], allow_pickle=True)
    np.save(tdir / "y_train.npy", y_all[:50], allow_pickle=False)
    np.save(tdir / "C_val.npy", X_all[50:70], allow_pickle=True)
    np.save(tdir / "y_val.npy", y_all[50:70], allow_pickle=False)
    np.save(tdir / "C_test.npy", X_all[70:], allow_pickle=True)
    np.save(tdir / "y_test.npy", y_all[70:], allow_pickle=False)

    def handler(idx, sys_p, user_p):
        if "senior ML engineer" in sys_p:
            return {
                "task_spec": {
                    "format": "npy", "modality": "tabular", "metric": "accuracy", "allow_pickle": True,
                    "train_features_path": "C_train.npy", "train_labels_path": "y_train.npy",
                    "val_features_path": "C_val.npy", "val_labels_path": "y_val.npy",
                },
                "eda_code": "import argparse, json\nfrom pathlib import Path\np=argparse.ArgumentParser();p.add_argument('--dev-dir');p.add_argument('--out-file');a=p.parse_args();Path(a.out_file).write_text('{\"ok\":true}')\n",
                "reason": "Detected tabular npy task",
            }
        if "research_plan" in sys_p or "Grandmaster ML/DL architect" in sys_p:
            return {"summary": "Linear + Trees", "paradigms": [{"family": "logistic"}, {"family": "extra_trees"}]}
        if "debugging" in sys_p:
            return {"reason": "Fixed syntax/runtime bug", "diagnosis": "Replaced crashing code", "code": TABULAR_SOLUTION_LOGISTIC.replace("{C_VAL}", "1.0")}
        if "ensemble" in sys_p.lower() and "member_ids" in sys_p:
            mids = [r["node_id"] for r in user_p["leaderboard"] if r["family"] != "ensemble"][:2]
            return {"family": "ensemble", "member_ids": mids, "reason": "Combine linear and tree", "hypothesis": "Diversity helps", "code": ENSEMBLE_TEMPLATE.replace("{MEMBERS_JSON}", json.dumps(mids))}
        if "AIDE-style" in sys_p:
            return {"action": "improve", "parent_id": "00", "family": "logistic", "reason": "Tune C", "hypothesis": "Higher C", "code": TABULAR_SOLUTION_LOGISTIC.replace("{C_VAL}", "2.0")}
        # Drafts: node 00 intentionally fails once to exercise autonomous debug recovery!
        if len(user_p.get("already_tried", [])) == 0:
            return {"family": "logistic", "reason": "Initial draft", "hypothesis": "Baseline", "code": "raise ValueError('intentional first bug')"}
        return {"family": "extra_trees", "reason": "Tree draft", "hypothesis": "Nonlinear interactions", "code": TABULAR_SOLUTION_RF}

    _install_mock_llm(monkeypatch, tmp_path, handler)
    run_out = tmp_path / "run_tab"
    monkeypatch.setattr(sys, "argv", [
        "superagent", "solve", "--task-dir", str(tdir), "--output", str(run_out),
        "--cv-folds", "3", "--draft-count", "2", "--max-trials", "3", "--ensemble-trials", "1", "--threads", "1",
    ])
    main()

    assert not list((run_out / "dev_data").rglob("*test*"))
    summary = json.loads((run_out / "summary.json").read_text())
    assert summary["test_evaluated"] is False
    assert summary["selected_family"] in {"logistic", "extra_trees", "ensemble"}
    exps = json.loads((run_out / "experiments.json").read_text())
    assert exps[0]["debug_attempts"] == 1 and exps[0]["status"] == "ok"
    assert audit_v2(run_out)["artifacts_valid"] is True

    # Evaluate once
    monkeypatch.setattr(sys, "argv", ["superagent", "evaluate-v2", "--run", str(run_out), "--threads", "1"])
    main()
    metrics = json.loads((run_out / "test_metrics.json").read_text())
    assert metrics["rows"] == 20 and metrics["accuracy"] >= 0.7
    assert audit_v2(run_out)["artifacts_valid"] is True

    # Reject second evaluation
    monkeypatch.setattr(sys, "argv", ["superagent", "evaluate-v2", "--run", str(run_out), "--threads", "1"])
    with pytest.raises(FileExistsError):
        main()

    # Standalone predict-v2 on unlabeled directory
    unlabeled = tmp_path / "unlabeled_tab"; unlabeled.mkdir()
    np.save(unlabeled / "X.npy", X_all[70:], allow_pickle=True)
    pred_out = tmp_path / "pred_tab"
    monkeypatch.setattr(sys, "argv", ["superagent", "predict-v2", "--run", str(run_out), "--data-dir", str(unlabeled), "--output-dir", str(pred_out), "--threads", "1"])
    main()
    assert len(pd.read_csv(pred_out / "preds.csv")) == 20

    # Tamper detection via audit_v2
    (run_out / "test_predictions.csv").write_text("tampered\n")
    audit_after_tamper = audit_v2(run_out)
    assert audit_after_tamper["artifacts_valid"] is False
    assert "artifact:test_predictions.csv" in audit_after_tamper["failures"]


def test_v2_pairwise_text_csv_and_non_accuracy_metric(tmp_path, monkeypatch):
    tdir = tmp_path / "pair_task"; tdir.mkdir()
    rows = []
    for i in range(40):
        good = f"amazing brilliant insight number {i}"
        bad = f"boring dull filler number {i}"
        if i % 2 == 0:
            rows.append({"headline_A": good, "headline_B": bad, "label": 1})
        else:
            rows.append({"headline_A": bad, "headline_B": good, "label": 0})
    pd.DataFrame(rows[:28]).to_csv(tdir / "train.csv", index=False)
    pd.DataFrame(rows[28:34]).to_csv(tdir / "val.csv", index=False)
    pd.DataFrame(rows[34:]).to_csv(tdir / "test.csv", index=False)

    def handler(idx, sys_p, user_p):
        if "senior ML engineer" in sys_p:
            return {
                "task_spec": {
                    "format": "csv", "modality": "text_pair", "metric": "accuracy",
                    "features": ["headline_A", "headline_B"], "target": "label",
                    "train_path": "train.csv", "val_path": "val.csv",
                },
                "eda_code": "import argparse, json\nfrom pathlib import Path\np=argparse.ArgumentParser();p.add_argument('--dev-dir');p.add_argument('--out-file');a=p.parse_args();Path(a.out_file).write_text('{}')\n",
                "reason": "Pairwise CSV",
            }
        if "Grandmaster ML/DL architect" in sys_p:
            return {"summary": "TFIDF", "paradigms": [{"family": "tfidf_lr"}]}
        return {"family": "tfidf_lr", "reason": "Pairwise baseline", "hypothesis": "Diff TFIDF", "code": TEXT_PAIR_SOLUTION}

    _install_mock_llm(monkeypatch, tmp_path, handler)
    run_out = tmp_path / "run_pair"
    monkeypatch.setattr(sys, "argv", [
        "superagent", "solve", "--task-dir", str(tdir), "--output", str(run_out),
        "--metric", "f1_macro", "--cv-folds", "3", "--draft-count", "1", "--max-trials", "1", "--ensemble-trials", "0", "--threads", "1",
    ])
    main()
    summary = json.loads((run_out / "summary.json").read_text())
    assert summary["metric"] == "f1_macro" and summary["cv_score"] >= 0.8
    assert audit_v2(run_out)["artifacts_valid"] is True

    monkeypatch.setattr(sys, "argv", ["superagent", "evaluate-v2", "--run", str(run_out), "--threads", "1"])
    main()
    tm = json.loads((run_out / "test_metrics.json").read_text())
    assert tm["metric"] == "f1_macro" and tm["score"] >= 0.8


def test_v2_image_folder_no_val_split_and_unlabeled_test(tmp_path, monkeypatch):
    tdir = tmp_path / "img_task"
    colors = {"red": (240, 20, 20), "green": (20, 240, 20), "blue": (20, 20, 240)}
    for cname, rgb in colors.items():
        cdir = tdir / "train" / cname
        cdir.mkdir(parents=True, exist_ok=True)
        for i in range(6):
            Image.new("RGB", (12, 12), color=rgb).save(cdir / f"{i}.png")
    test_dir = tdir / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    for i, rgb in enumerate(colors.values()):
        Image.new("RGB", (12, 12), color=rgb).save(test_dir / f"sample_{i}.png")

    def handler(idx, sys_p, user_p):
        if "senior ML engineer" in sys_p:
            return {
                "task_spec": {"format": "image_folder", "modality": "image", "metric": "accuracy", "train_dir": "train", "val_dir": None},
                "eda_code": "import argparse, json\nfrom pathlib import Path\np=argparse.ArgumentParser();p.add_argument('--dev-dir');p.add_argument('--out-file');a=p.parse_args();Path(a.out_file).write_text('{}')\n",
                "reason": "Image folder with 3 classes",
            }
        if "Grandmaster ML/DL architect" in sys_p:
            return {"summary": "Color pixels LR", "paradigms": [{"family": "vision_lr"}]}
        return {"family": "vision_lr", "reason": "Baseline vision", "hypothesis": "RGB separation", "code": IMAGE_FOLDER_SOLUTION}

    _install_mock_llm(monkeypatch, tmp_path, handler)
    run_out = tmp_path / "run_img"
    monkeypatch.setattr(sys, "argv", [
        "superagent", "solve", "--task-dir", str(tdir), "--output", str(run_out),
        "--cv-folds", "3", "--draft-count", "1", "--max-trials", "1", "--ensemble-trials", "0", "--threads", "1",
    ])
    main()
    summary = json.loads((run_out / "summary.json").read_text())
    assert summary["modality"] == "image" and summary["cv_score"] >= 0.9
    assert not (run_out / "dev_data" / "test").exists()

    monkeypatch.setattr(sys, "argv", ["superagent", "evaluate-v2", "--run", str(run_out), "--threads", "1"])
    main()
    summary_after = json.loads((run_out / "summary.json").read_text())
    assert summary_after["test_evaluated"] is True and summary_after["test_score"] is None
    assert len(pd.read_csv(run_out / "test_predictions.csv")) == 3
    assert audit_v2(run_out)["artifacts_valid"] is True


def test_v2_security_isolation_and_budget_guard(tmp_path, monkeypatch):
    # 1. Test entry detection & dev_workspace isolation
    assert is_test_entry("test.csv") and is_test_entry("C_test.npy") and is_test_entry("y_test.npy")
    assert not is_test_entry("contest_train.csv") and not is_test_entry("latest_features.csv")

    tdir = tmp_path / "raw_task"; tdir.mkdir()
    (tdir / "train.csv").write_text("x,y\n1,0\n")
    (tdir / "test.csv").write_text("x,y\n2,1\n")
    (tdir / "test_imgs").mkdir(); (tdir / "test_imgs/a.png").write_text("x")
    dev_dir, manifest = prepare_dev_workspace(tdir, tmp_path / "isolated_run")
    assert (dev_dir / "train.csv").exists()
    assert not (dev_dir / "test.csv").exists() and not (dev_dir / "test_imgs").exists()
    assert "test.csv" not in manifest

    # 2. Static code safety guard
    assert check_code_safety("import os\nx = os.environ.get('SUPERAGENT_API_KEY')")
    assert check_code_safety("p = '../test.csv'")
    assert check_code_safety(f"open('{tdir}/test.csv')", forbidden_paths=[str(tdir)])
    assert not check_code_safety("import numpy as np\nx = np.zeros(3)")

    # 3. Budget ceiling & tamper audit detection
    monkeypatch.setenv("SUPERAGENT_API_KEY", "secret-val")
    prov = json.loads((ROOT / "configs/provider.v2_pro.json").read_text())
    ledger = tmp_path / ".budget/b.jsonl"
    client = v2_llm.AuditedLLMClient(prov, Journal(tmp_path / "ev.jsonl"), ledger, budget_limit_rmb=Decimal("20"))
    client.spent = Decimal("19.99")
    with pytest.raises(BudgetStop):
        client.call_json("sys", {"hello": "world"})
    client.close()


def test_v2_streaming_usage_and_reassembly(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPERAGENT_API_KEY", "secret-val")
    prov = json.loads((ROOT / "configs/provider.v2_flash.json").read_text())
    ledger = tmp_path / ".budget/stream.jsonl"
    client = v2_llm.AuditedLLMClient(prov, Journal(tmp_path / "ev.jsonl"), ledger, budget_limit_rmb=Decimal("20"))

    sse_lines = [
        b'data: {"id":"cmpl-1","model":"DeepSeek-V4.1-Flash","choices":[{"index":0,"delta":{"reasoning_content":"think"}}]}',
        b'data: {"id":"cmpl-1","model":"DeepSeek-V4.1-Flash","choices":[{"index":0,"delta":{"content":"{\\"ok\\": "}}]}',
        b'data: {"id":"cmpl-1","model":"DeepSeek-V4.1-Flash","choices":[{"index":0,"delta":{"content":"true}"},"finish_reason":"stop"}]}',
        b'data: {"id":"cmpl-1","model":"DeepSeek-V4.1-Flash","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":50,"total_tokens":150}}',
        b'data: [DONE]',
    ]

    class FakeStreamResp:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def raise_for_status(self):
            pass
        def iter_lines(self, decode_unicode=True):
            return [l.decode("utf-8") if decode_unicode else l for l in sse_lines]

    monkeypatch.setattr(v2_llm.requests, "post", lambda *a, **kw: FakeStreamResp())
    out = client.call_json("sys", {"ping": 1}, role_tag="stream_test")
    assert out == {"ok": True}
    assert client.run_spent == Decimal("0.0006")
    client.close()


def test_v2_json_plus_raw_python_block_extraction(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPERAGENT_API_KEY", "secret-val")
    prov = json.loads((ROOT / "configs/provider.v2_flash.json").read_text())
    prov["stream"] = False
    ledger = tmp_path / ".budget/pyblock.jsonl"
    client = v2_llm.AuditedLLMClient(prov, Journal(tmp_path / "ev.jsonl"), ledger, budget_limit_rmb=Decimal("20"))
    raw = '```json\n{"family": "catboost", "reason": "test", "hypothesis": "h"}\n```\n\n```python\nprint("hello")\n```\n'

    class R:
        def raise_for_status(self):
            pass
        def json(self):
            return {"model": "DeepSeek-V4.1-Flash", "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}, "choices": [{"message": {"content": raw}}]}

    monkeypatch.setattr(v2_llm.requests, "post", lambda *a, **kw: R())
    out = client.call_json("sys", {"x": 1}, role_tag="py_block_test", code_key="code")
    assert out["family"] == "catboost" and out["code"] == 'print("hello")'
    client.close()


def test_v2_canonical_loaders_and_nan_safe_diagnostics(tmp_path):
    from superagent.runtime_utils import load_dev_dataset, load_predict_inputs
    from superagent.v2_ingest import build_canonical_splits
    from superagent.v2_search import _compute_oof_diagnostics

    X_tr = np.array([[1, "a"], [2, "b"], [3, "a"], [4, "b"], [5, "a"], [6, "b"]], dtype=object)
    y_tr = np.array([0, 1, 0, 1, 0, 1])
    X_val = np.array([[7, "a"], [8, "b"]], dtype=object)
    y_val = np.array([0, 1])
    dev_dir = tmp_path / "dev"; dev_dir.mkdir()
    np.save(dev_dir / "C_train.npy", X_tr, allow_pickle=True)
    np.save(dev_dir / "y_train.npy", y_tr, allow_pickle=False)
    np.save(dev_dir / "C_val.npy", X_val, allow_pickle=True)
    np.save(dev_dir / "y_val.npy", y_val, allow_pickle=False)

    spec = {
        "format": "npy", "modality": "tabular", "metric": "accuracy", "allow_pickle": True,
        "feature_names": ["num_col", "cat_col"],
        "train_features_path": "C_train.npy", "train_labels_path": "y_train.npy",
        "val_features_path": "C_val.npy", "val_labels_path": "y_val.npy",
    }
    meta = build_canonical_splits(dev_dir, spec, tmp_path / "run", n_folds=2, seed=42)
    X_df, y_arr, folds_arr, splits_meta = load_dev_dataset(dev_dir)
    assert list(X_df.columns) == ["num_col", "cat_col"] and len(X_df) == 8 and len(y_arr) == 8

    pred_dir = tmp_path / "pred_in"; pred_dir.mkdir()
    np.save(pred_dir / "C_test.npy", X_val, allow_pickle=True)
    X_t = load_predict_inputs(pred_dir, splits_meta["task_spec"])
    assert list(X_t.columns) == ["num_col", "cat_col"] and len(X_t) == 2

    # Constant predictions must be rejected cleanly
    const_probs = np.tile([0.9, 0.1], (8, 1))
    with pytest.raises(ValueError, match="single constant class"):
        _compute_oof_diagnostics(const_probs, y_arr, np.array(["train"]*6 + ["val"]*2), folds_arr, [0, 1], "accuracy", True, [], tmp_path)

    # Zero-variance vs valid OOF must not produce NaN correlation
    valid_probs = np.array([[0.9, 0.1], [0.1, 0.9]] * 4, dtype=np.float32)
    diag = _compute_oof_diagnostics(valid_probs, y_arr, np.array(["train"]*6 + ["val"]*2), folds_arr, [0, 1], "accuracy", True, [], tmp_path)
    assert np.isfinite(diag["cv_score"]) and diag["orig_val_score"] == 1.0


def test_v2_csv_image_table_hybrid_and_test_isolation(tmp_path, monkeypatch):
    tdir = tmp_path / "hybrid_img_task"
    img_dir = tdir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(24):
        cls = "red" if i % 2 == 0 else "blue"
        rgb = (240, 20, 20) if cls == "red" else (20, 20, 240)
        fname = f"sample_{i:02d}.png"
        Image.new("RGB", (12, 12), color=rgb).save(img_dir / fname)
        rows.append({"image_file": fname, "extra_num": 1.0 if cls == "red" else -1.0, "label": cls})
    pd.DataFrame(rows[:14]).to_csv(tdir / "train.csv", index=False)
    pd.DataFrame(rows[14:18]).to_csv(tdir / "val.csv", index=False)
    pd.DataFrame(rows[18:]).to_csv(tdir / "test.csv", index=False)

    hybrid_solution = '''import argparse, json
from pathlib import Path
import joblib, numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from superagent.runtime_utils import compute_metric, encode_labels, load_dev_dataset, load_predict_inputs, save_prediction_bundle, set_seed

def featurize(df, img_col):
    feats = []
    for p, ex in zip(df[img_col].tolist(), df["extra_num"].astype(float).tolist()):
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        feats.append([float(arr[..., 0].mean()), float(arr[..., 1].mean()), float(arr[..., 2].mean()), ex])
    return np.asarray(feats, dtype=np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--dev-dir"); ap.add_argument("--data-dir"); ap.add_argument("--artifacts-dir")
    ap.add_argument("--out-dir", required=True); ap.add_argument("--seed", type=int, default=3102)
    a = ap.parse_args(); set_seed(a.seed)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    if a.mode == "train":
        X, y, folds, splits = load_dev_dataset(a.dev_dir)
        spec = splits["task_spec"]; classes = splits["classes"]
        img_col = spec["image_col"]
        Xf = featurize(X, img_col); y_idx, _ = encode_labels(y, classes=classes)
        oof = np.zeros((len(y_idx), len(classes)), dtype=np.float32)
        art = out / "model_artifacts"; art.mkdir(exist_ok=True)
        for f in sorted(set(folds.tolist())):
            tr, va = folds != f, folds == f
            clf = LogisticRegression(max_iter=200).fit(Xf[tr], y_idx[tr])
            oof[va] = clf.predict_proba(Xf[va])
            joblib.dump(clf, art / f"fold_{f}.joblib")
        (art / "classes.json").write_text(json.dumps(classes))
        (art / "task_spec.json").write_text(json.dumps(spec))
        np.save(out / "oof_probs.npy", oof, allow_pickle=False)
        preds = np.asarray([classes[i] for i in np.argmax(oof, axis=1)])
        np.save(out / "oof_preds.npy", preds, allow_pickle=False)
        (out / "metrics.json").write_text(json.dumps({"cv_score": compute_metric(y_idx, y_prob=oof, metric=splits["metric"])}))
    else:
        art = Path(a.artifacts_dir)
        spec = json.loads((art / "task_spec.json").read_text())
        classes = json.loads((art / "classes.json").read_text())
        X_t = load_predict_inputs(a.data_dir, spec)
        Xf = featurize(X_t, spec["image_col"])
        models = [joblib.load(p) for p in sorted(art.glob("fold_*.joblib"))]
        probs = np.mean([m.predict_proba(Xf) for m in models], axis=0).astype(np.float32)
        preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
        save_prediction_bundle(out, preds, probs, classes)

if __name__ == "__main__":
    main()
'''

    def handler(idx, sys_p, user_p):
        if "senior ML engineer" in sys_p:
            # Intentionally omit image_col & leave modality='auto' to test automatic hybrid detection
            return {
                "task_spec": {
                    "format": "csv", "modality": "auto", "metric": "accuracy",
                    "features": ["image_file", "extra_num"], "target": "label",
                    "train_path": "train.csv", "val_path": "val.csv",
                },
                "eda_code": "import argparse\nfrom pathlib import Path\np=argparse.ArgumentParser();p.add_argument('--dev-dir');p.add_argument('--out-file');a=p.parse_args();Path(a.out_file).write_text('{}')\n",
                "reason": "Hybrid CSV + images task",
            }
        if "Grandmaster ML/DL architect" in sys_p:
            return {"summary": "Image+tab", "paradigms": [{"family": "vision_lr"}]}
        return {"family": "vision_lr", "reason": "Baseline", "hypothesis": "RGB", "code": hybrid_solution}

    _install_mock_llm(monkeypatch, tmp_path, handler)
    run_out = tmp_path / "run_hybrid"
    monkeypatch.setattr(sys, "argv", [
        "superagent", "solve", "--task-dir", str(tdir), "--output", str(run_out),
        "--cv-folds", "3", "--draft-count", "1", "--max-trials", "1", "--ensemble-trials", "0", "--threads", "1",
    ])
    main()
    summary = json.loads((run_out / "summary.json").read_text())
    assert summary["modality"] == "image" and summary["cv_score"] >= 0.8
    assert not (run_out / "dev_data" / "test.csv").exists()

    monkeypatch.setattr(sys, "argv", ["superagent", "evaluate-v2", "--run", str(run_out), "--threads", "1"])
    main()
    tm = json.loads((run_out / "test_metrics.json").read_text())
    assert tm["rows"] == 6 and tm["accuracy"] >= 0.8
    assert audit_v2(run_out)["artifacts_valid"] is True

    # Standalone predict-v2 on unlabeled CSV + images directory
    unlabeled = tmp_path / "unlabeled_hybrid"
    (unlabeled / "images").mkdir(parents=True, exist_ok=True)
    for i in range(18, 24):
        shutil_src = img_dir / f"sample_{i:02d}.png"
        (unlabeled / "images" / shutil_src.name).write_bytes(shutil_src.read_bytes())
    pd.DataFrame(rows[18:])[["image_file", "extra_num"]].to_csv(unlabeled / "test.csv", index=False)
    pred_out = tmp_path / "pred_hybrid"
    monkeypatch.setattr(sys, "argv", ["superagent", "predict-v2", "--run", str(run_out), "--data-dir", str(unlabeled), "--output-dir", str(pred_out), "--threads", "1"])
    main()
    assert len(pd.read_csv(pred_out / "preds.csv")) == 6


def test_v2_predict_only_debug_skips_retrain(tmp_path, monkeypatch):
    rng = np.random.default_rng(11)
    X_all = rng.normal(size=(60, 4)).astype(np.float32)
    y_all = (X_all[:, 0] > 0).astype(int)
    tdir = tmp_path / "dbg_skip_task"; tdir.mkdir()
    np.save(tdir / "X_train.npy", X_all[:50], allow_pickle=False)
    np.save(tdir / "y_train.npy", y_all[:50], allow_pickle=False)
    np.save(tdir / "X_test.npy", X_all[50:], allow_pickle=False)
    np.save(tdir / "y_test.npy", y_all[50:], allow_pickle=False)

    counter_file = tmp_path / "train_calls.txt"
    base_code = f'''import argparse, json
from pathlib import Path
import joblib, numpy as np
from sklearn.linear_model import LogisticRegression
from superagent.runtime_utils import compute_metric, encode_labels, load_dev_dataset, load_predict_inputs, save_prediction_bundle, set_seed

COUNTER = Path({json.dumps(str(counter_file))})

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True)
    p.add_argument("--dev-dir"); p.add_argument("--data-dir"); p.add_argument("--artifacts-dir")
    p.add_argument("--out-dir", required=True); p.add_argument("--seed", type=int, default=3102)
    a = p.parse_args(); set_seed(a.seed)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    if a.mode == "train":
        n = int(COUNTER.read_text()) if COUNTER.exists() else 0
        COUNTER.write_text(str(n + 1))
        X, y, folds, splits = load_dev_dataset(a.dev_dir)
        Xv = X.to_numpy(dtype=np.float32)
        classes = splits["classes"]; y_idx, _ = encode_labels(y, classes=classes)
        oof = np.zeros((len(y_idx), len(classes)), dtype=np.float32)
        art = out / "model_artifacts"; art.mkdir(exist_ok=True)
        for f in sorted(set(folds.tolist())):
            tr, va = folds != f, folds == f
            clf = LogisticRegression(max_iter=200).fit(Xv[tr], y_idx[tr])
            oof[va] = clf.predict_proba(Xv[va])
            joblib.dump(clf, art / f"fold_{{f}}.joblib")
        (art / "classes.json").write_text(json.dumps(classes))
        (art / "task_spec.json").write_text(json.dumps(splits["task_spec"]))
        np.save(out / "oof_probs.npy", oof, allow_pickle=False)
        np.save(out / "oof_preds.npy", np.asarray([classes[i] for i in np.argmax(oof, axis=1)]), allow_pickle=False)
        (out / "metrics.json").write_text(json.dumps({{"cv_score": compute_metric(y_idx, y_prob=oof, metric=splits["metric"])}}))
    else:
        __PREDICT_BODY__

if __name__ == "__main__":
    main()
'''
    broken_predict = base_code.replace("__PREDICT_BODY__", 'raise RuntimeError("broken predict path")')
    fixed_predict = base_code.replace(
        "__PREDICT_BODY__",
        '''art = Path(a.artifacts_dir)
        spec = json.loads((art / "task_spec.json").read_text())
        classes = json.loads((art / "classes.json").read_text())
        X_t = load_predict_inputs(a.data_dir, spec).to_numpy(dtype=np.float32)
        models = [joblib.load(p) for p in sorted(art.glob("fold_*.joblib"))]
        probs = np.mean([m.predict_proba(X_t) for m in models], axis=0).astype(np.float32)
        preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
        save_prediction_bundle(out, preds, probs, classes)'''
    )

    def handler(idx, sys_p, user_p):
        if "senior ML engineer" in sys_p:
            return {
                "task_spec": {
                    "format": "npy", "modality": "tabular", "metric": "accuracy", "allow_pickle": False,
                    "train_features_path": "X_train.npy", "train_labels_path": "y_train.npy",
                },
                "eda_code": "import argparse\nfrom pathlib import Path\np=argparse.ArgumentParser();p.add_argument('--dev-dir');p.add_argument('--out-file');a=p.parse_args();Path(a.out_file).write_text('{}')\n",
                "reason": "Tabular npy",
            }
        if "Grandmaster ML/DL architect" in sys_p:
            return {"summary": "LR", "paradigms": [{"family": "logistic"}]}
        if "debugging" in sys_p:
            assert user_p.get("smoke_predict_only") is True
            assert "classes.json" in user_p.get("existing_artifact_files", [])
            return {"reason": "Fixed predict only", "diagnosis": "Fixed predict bug", "skip_retrain": True, "code": fixed_predict}
        return {"family": "logistic", "reason": "Draft", "hypothesis": "Linear", "code": broken_predict}

    _install_mock_llm(monkeypatch, tmp_path, handler)
    run_out = tmp_path / "run_skip_retrain"
    monkeypatch.setattr(sys, "argv", [
        "superagent", "solve", "--task-dir", str(tdir), "--output", str(run_out),
        "--cv-folds", "3", "--draft-count", "1", "--max-trials", "1", "--ensemble-trials", "0", "--threads", "1",
    ])
    main()
    exps = json.loads((run_out / "experiments.json").read_text())
    assert exps[0]["status"] == "ok" and exps[0]["debug_attempts"] == 1
    assert int(counter_file.read_text()) == 1
    assert audit_v2(run_out)["artifacts_valid"] is True


def test_v2_deterministic_auto_ensemble_beats_single_models(tmp_path, monkeypatch):
    # Two complementary models: model_a sees only feature 0 (informative on even rows);
    # model_b sees only feature 1 (informative on odd rows). Both score ~0.75 individually,
    # while nested-OOF auto-ensemble scores >= 0.90.
    n_dev, n_test = 120, 40
    n_total = n_dev + n_test
    rng = np.random.default_rng(17)
    y_all = rng.integers(0, 2, size=n_total)
    X_all = np.zeros((n_total, 2), dtype=np.float32)
    for i in range(n_total):
        sign = 3.0 if y_all[i] == 1 else -3.0
        if i % 2 == 0:
            X_all[i, 0] = sign + float(rng.normal(0, 0.1))
            X_all[i, 1] = float(rng.normal(0, 0.05))
        else:
            X_all[i, 0] = float(rng.normal(0, 0.05))
            X_all[i, 1] = sign + float(rng.normal(0, 0.1))

    tdir = tmp_path / "auto_ens_task"; tdir.mkdir()
    np.save(tdir / "X_train.npy", X_all[:n_dev], allow_pickle=False)
    np.save(tdir / "y_train.npy", y_all[:n_dev], allow_pickle=False)
    np.save(tdir / "X_test.npy", X_all[n_dev:], allow_pickle=False)
    np.save(tdir / "y_test.npy", y_all[n_dev:], allow_pickle=False)

    col_sol_tmpl = '''import argparse, json
from pathlib import Path
import joblib, numpy as np
from sklearn.linear_model import LogisticRegression
from superagent.runtime_utils import compute_metric, encode_labels, load_dev_dataset, load_predict_inputs, save_prediction_bundle, set_seed

COL = __COL__

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True)
    p.add_argument("--dev-dir"); p.add_argument("--data-dir"); p.add_argument("--artifacts-dir")
    p.add_argument("--out-dir", required=True); p.add_argument("--seed", type=int, default=3102)
    a = p.parse_args(); set_seed(a.seed)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    if a.mode == "train":
        X, y, folds, splits = load_dev_dataset(a.dev_dir)
        Xv = X.to_numpy(dtype=np.float32)[:, [COL]]
        classes = splits["classes"]; y_idx, _ = encode_labels(y, classes=classes)
        oof = np.zeros((len(y_idx), len(classes)), dtype=np.float32)
        art = out / "model_artifacts"; art.mkdir(exist_ok=True)
        for f in sorted(set(folds.tolist())):
            tr, va = folds != f, folds == f
            clf = LogisticRegression(C=5.0, max_iter=200).fit(Xv[tr], y_idx[tr])
            oof[va] = clf.predict_proba(Xv[va])
            joblib.dump(clf, art / f"fold_{f}.joblib")
        (art / "classes.json").write_text(json.dumps(classes))
        (art / "task_spec.json").write_text(json.dumps(splits["task_spec"]))
        np.save(out / "oof_probs.npy", oof, allow_pickle=False)
        np.save(out / "oof_preds.npy", np.asarray([classes[i] for i in np.argmax(oof, axis=1)]), allow_pickle=False)
        (out / "metrics.json").write_text(json.dumps({"cv_score": compute_metric(y_idx, y_prob=oof, metric=splits["metric"])}))
    else:
        art = Path(a.artifacts_dir)
        spec = json.loads((art / "task_spec.json").read_text())
        classes = json.loads((art / "classes.json").read_text())
        X_t = load_predict_inputs(a.data_dir, spec).to_numpy(dtype=np.float32)[:, [COL]]
        models = [joblib.load(p) for p in sorted(art.glob("fold_*.joblib"))]
        probs = np.mean([m.predict_proba(X_t) for m in models], axis=0).astype(np.float32)
        preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
        save_prediction_bundle(out, preds, probs, classes)

if __name__ == "__main__":
    main()
'''
    sol_a = col_sol_tmpl.replace("__COL__", "0")
    sol_b = col_sol_tmpl.replace("__COL__", "1")

    def handler(idx, sys_p, user_p):
        if "senior ML engineer" in sys_p:
            return {
                "task_spec": {
                    "format": "npy", "modality": "tabular", "metric": "accuracy", "allow_pickle": False,
                    "train_features_path": "X_train.npy", "train_labels_path": "y_train.npy",
                },
                "eda_code": "import argparse\nfrom pathlib import Path\np=argparse.ArgumentParser();p.add_argument('--dev-dir');p.add_argument('--out-file');a=p.parse_args();Path(a.out_file).write_text('{}')\n",
                "reason": "Complementary tabular task",
            }
        if "Grandmaster ML/DL architect" in sys_p:
            return {"summary": "Two halves", "paradigms": [{"family": "model_a"}, {"family": "model_b"}]}
        if "ensemble" in sys_p.lower() and "member_ids" in sys_p:
            mids = ["00", "01"]
            return {"family": "ensemble", "member_ids": mids, "reason": "LLM equal ensemble", "hypothesis": "Combine", "code": ENSEMBLE_TEMPLATE.replace("{MEMBERS_JSON}", json.dumps(mids))}
        if len(user_p.get("already_tried", [])) == 0:
            return {"family": "model_a", "reason": "Col 0", "hypothesis": "H0", "code": sol_a}
        return {"family": "model_b", "reason": "Col 1", "hypothesis": "H1", "code": sol_b}

    _install_mock_llm(monkeypatch, tmp_path, handler)
    run_out = tmp_path / "run_auto_ens"
    monkeypatch.setattr(sys, "argv", [
        "superagent", "solve", "--task-dir", str(tdir), "--output", str(run_out),
        "--cv-folds", "3", "--draft-count", "2", "--max-trials", "2", "--ensemble-trials", "1", "--threads", "1",
    ])
    main()
    summary = json.loads((run_out / "summary.json").read_text())
    exps = json.loads((run_out / "experiments.json").read_text())
    best_single = max(exps[0]["cv_score"], exps[1]["cv_score"])
    assert summary["selected_family"] == "ensemble"
    assert summary["cv_score"] >= 0.90 and summary["cv_score"] > best_single
    assert audit_v2(run_out)["artifacts_valid"] is True

    monkeypatch.setattr(sys, "argv", ["superagent", "evaluate-v2", "--run", str(run_out), "--threads", "1"])
    main()
    tm = json.loads((run_out / "test_metrics.json").read_text())
    assert tm["accuracy"] >= 0.90 and audit_v2(run_out)["artifacts_valid"] is True


def test_v2_smoke_predict_rejects_degenerate_zero_probs(tmp_path):
    from superagent.v2_sandbox import run_smoke_predict

    smoke_dir = tmp_path / "smoke"
    smoke_dir.mkdir()
    np.save(smoke_dir / "X_test.npy", np.zeros((6, 2), dtype=np.float32), allow_pickle=False)
    art_dir = tmp_path / "model_artifacts"
    art_dir.mkdir()

    bad_sol = tmp_path / "bad_sol.py"
    bad_sol.write_text(
        "import argparse\nfrom pathlib import Path\nimport numpy as np\n"
        "from superagent.runtime_utils import save_prediction_bundle\n"
        "ap=argparse.ArgumentParser()\n"
        "ap.add_argument('--mode'); ap.add_argument('--data-dir'); ap.add_argument('--artifacts-dir'); ap.add_argument('--out-dir')\n"
        "a=ap.parse_args()\n"
        "probs=np.zeros((6, 2), dtype=np.float32)\n"
        "save_prediction_bundle(a.out_dir, np.zeros(6, dtype=int), probs, [0, 1])\n"
    )
    res_zero = run_smoke_predict(bad_sol, art_dir, smoke_dir, tmp_path / "out_zero", expected_rows=6, valid_classes=[0, 1])
    assert res_zero["ok"] is False and "sum to 1.0" in res_zero["error"]

    const_sol = tmp_path / "const_sol.py"
    const_sol.write_text(
        bad_sol.read_text().replace(
            "probs=np.zeros((6, 2), dtype=np.float32)",
            "probs=np.tile(np.array([[0.7, 0.3]], dtype=np.float32), (6, 1))",
        )
    )
    res_const = run_smoke_predict(const_sol, art_dir, smoke_dir, tmp_path / "out_const", expected_rows=6, valid_classes=[0, 1])
    assert res_const["ok"] is False and "constant/degenerate" in res_const["error"]


def test_v2_auto_ensemble_runs_on_low_remaining_and_blends_smoothly(tmp_path, monkeypatch):
    from superagent.v2_search import _build_auto_ensemble_code

    # 1. Verify _build_auto_ensemble_code compiles and exercises log-loss + logit + threshold logic cleanly
    ens_src = _build_auto_ensemble_code(["00", "01"], "accuracy")
    compile(ens_src, "<auto_ensemble>", "exec")
    assert '"logloss"' in ens_src or '"logit"' in ens_src

    # 2. Verify Phase 4 auto_ensemble still runs even when Phase 2 exhausts time_budget
    rng = np.random.default_rng(11)
    n_dev = 60
    X_all = rng.normal(size=(n_dev, 2)).astype(np.float32)
    y_all = ((X_all[:, 0] + X_all[:, 1]) > 0).astype(int)
    tdir = tmp_path / "ens_reserve_task"; tdir.mkdir()
    np.save(tdir / "X_train.npy", X_all, allow_pickle=False)
    np.save(tdir / "y_train.npy", y_all, allow_pickle=False)

    sol_tmpl = '''import argparse, json
from pathlib import Path
import joblib, numpy as np
from sklearn.linear_model import LogisticRegression
from superagent.runtime_utils import compute_metric, encode_labels, load_dev_dataset, load_predict_inputs, save_prediction_bundle, set_seed

COL = __COL__

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True)
    p.add_argument("--dev-dir"); p.add_argument("--data-dir"); p.add_argument("--artifacts-dir")
    p.add_argument("--out-dir", required=True); p.add_argument("--seed", type=int, default=3102)
    a = p.parse_args(); set_seed(a.seed)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    if a.mode == "train":
        X, y, folds, splits = load_dev_dataset(a.dev_dir)
        Xv = X.to_numpy(dtype=np.float32)[:, [COL]]
        classes = splits["classes"]; y_idx, _ = encode_labels(y, classes=classes)
        oof = np.zeros((len(y_idx), len(classes)), dtype=np.float32)
        art = out / "model_artifacts"; art.mkdir(exist_ok=True)
        for f in sorted(set(folds.tolist())):
            tr, va = folds != f, folds == f
            clf = LogisticRegression(C=2.0, max_iter=200).fit(Xv[tr], y_idx[tr])
            oof[va] = clf.predict_proba(Xv[va])
            joblib.dump(clf, art / f"fold_{f}.joblib")
        (art / "classes.json").write_text(json.dumps(classes))
        (art / "task_spec.json").write_text(json.dumps(splits["task_spec"]))
        np.save(out / "oof_probs.npy", oof, allow_pickle=False)
        np.save(out / "oof_preds.npy", np.asarray([classes[i] for i in np.argmax(oof, axis=1)]), allow_pickle=False)
        (out / "metrics.json").write_text(json.dumps({"cv_score": compute_metric(y_idx, y_prob=oof, metric=splits["metric"])}))
    else:
        art = Path(a.artifacts_dir)
        spec = json.loads((art / "task_spec.json").read_text())
        classes = json.loads((art / "classes.json").read_text())
        X_t = load_predict_inputs(a.data_dir, spec).to_numpy(dtype=np.float32)[:, [COL]]
        models = [joblib.load(p) for p in sorted(art.glob("fold_*.joblib"))]
        probs = np.mean([m.predict_proba(X_t) for m in models], axis=0).astype(np.float32)
        preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
        save_prediction_bundle(out, preds, probs, classes)

if __name__ == "__main__":
    main()
'''

    import time as real_time
    import superagent.v2_search as vs
    exhausted = {"flag": False}
    base_t = real_time.monotonic()

    class FakeTime:
        sleep = staticmethod(real_time.sleep)

        @staticmethod
        def monotonic():
            return base_t + (5000.0 if exhausted["flag"] else 0.0)

    monkeypatch.setattr(vs, "time", FakeTime)
    orig_exec = vs._execute_and_debug_node

    def wrapped_exec(*args, **kwargs):
        res = orig_exec(*args, **kwargs)
        if kwargs.get("node_id") == "01":
            exhausted["flag"] = True
        return res

    monkeypatch.setattr(vs, "_execute_and_debug_node", wrapped_exec)

    def handler(idx, sys_p, user_p):
        if "senior ML engineer" in sys_p:
            return {
                "task_spec": {
                    "format": "npy", "modality": "tabular", "metric": "accuracy", "allow_pickle": False,
                    "train_features_path": "X_train.npy", "train_labels_path": "y_train.npy",
                },
                "eda_code": "import argparse\nfrom pathlib import Path\np=argparse.ArgumentParser();p.add_argument('--dev-dir');p.add_argument('--out-file');a=p.parse_args();Path(a.out_file).write_text('{}')\n",
                "reason": "Synthetic",
            }
        if "Grandmaster ML/DL architect" in sys_p:
            return {"summary": "2 cols", "paradigms": [{"family": "fam0"}, {"family": "fam1"}]}
        n_tried = len(user_p.get("already_tried", []))
        return {"family": f"fam{n_tried}", "reason": "Draft", "hypothesis": "H", "code": sol_tmpl.replace("__COL__", str(n_tried % 2))}

    _install_mock_llm(monkeypatch, tmp_path, handler)
    run_out = tmp_path / "run_low_rem"
    monkeypatch.setattr(sys, "argv", [
        "superagent", "solve", "--task-dir", str(tdir), "--output", str(run_out),
        "--cv-folds", "3", "--draft-count", "2", "--max-trials", "4", "--ensemble-trials", "1",
        "--time-budget", "1000", "--threads", "1",
    ])
    main()
    exps = json.loads((run_out / "experiments.json").read_text())
    assert any(n["phase"] == "ensemble" and n["status"] == "ok" for n in exps)
    assert audit_v2(run_out)["artifacts_valid"] is True
