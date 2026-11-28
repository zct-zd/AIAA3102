import argparse, json, pickle, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from superagent.runtime_utils import compute_metric, encode_labels, is_higher_better, load_dev_dataset, save_prediction_bundle

MEMBER_IDS = ["06", "07", "02", "01", "03", "04"]
METRIC = "accuracy"


def _norm_probs(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def _apply_blend(prob_list: list[np.ndarray], w: np.ndarray, mode: str) -> np.ndarray:
    if mode == "logit":
        logp = np.zeros_like(prob_list[0], dtype=np.float64)
        for wi, p in zip(w, prob_list):
            if wi > 0:
                logp += wi * np.log(np.clip(p, 1e-6, 1.0))
        logp -= logp.max(axis=1, keepdims=True)
        return _norm_probs(np.exp(logp))
    blend = np.zeros_like(prob_list[0], dtype=np.float64)
    for wi, p in zip(w, prob_list):
        if wi > 0:
            blend += wi * p
    return _norm_probs(blend)


def _apply_thr(probs: np.ndarray, thr: float) -> np.ndarray:
    if probs.shape[1] != 2 or abs(float(thr) - 0.5) < 1e-6:
        return probs
    p1 = np.clip(probs[:, 1], 1e-6, 1.0 - 1e-6)
    logit_p1 = np.log(p1 / (1.0 - p1))
    logit_thr = float(np.log(float(thr) / (1.0 - float(thr))))
    adj_p1 = 1.0 / (1.0 + np.exp(-np.clip(logit_p1 - logit_thr, -30.0, 30.0)))
    return _norm_probs(np.stack([1.0 - adj_p1, adj_p1], axis=1))


def _score_pair(y_idx: np.ndarray, probs: np.ndarray, classes: list) -> tuple[float, float]:
    val = compute_metric(y_idx, y_prob=probs, metric=METRIC)
    primary = val if is_higher_better(METRIC) else -val
    ll = compute_metric(y_idx, y_prob=probs, metric="log_loss")
    return (round(primary, 9), -round(ll, 9))


def _fit_stacker(prob_list: list[np.ndarray], y_idx: np.ndarray, n_classes: int, c_val: float, seed: int):
    feats = np.hstack([np.log(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in prob_list])
    clf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
    clf.fit(feats, y_idx)
    return clf, n_classes


def _predict_stacker(clf, n_classes: int, prob_list: list[np.ndarray]) -> np.ndarray:
    feats = np.hstack([np.log(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in prob_list])
    raw = clf.predict_proba(feats)
    out = np.full((len(feats), n_classes), 1e-6, dtype=np.float64)
    for col_i, cls_id in enumerate(clf.classes_):
        out[:, int(cls_id)] = raw[:, col_i]
    return _norm_probs(out)


def _select_inner_strategy(member_probs: list[np.ndarray], y_idx: np.ndarray, classes: list, seed: int) -> dict:
    m = len(member_probs)
    n_cls = len(classes)
    _, counts = np.unique(y_idx, return_counts=True)
    n_splits = max(0, min(3, int(counts.min())))
    if n_splits < 2:
        w = np.ones(m, dtype=np.float64) / m
        return {"type": "blend", "mode": "prob", "weights": w.tolist(), "thr": 0.5}

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    inner_splits = list(skf.split(np.zeros(len(y_idx)), y_idx))

    best_key = (-1e18, -1e18)
    best_cfg = {"type": "blend", "mode": "prob", "weights": (np.ones(m) / m).tolist(), "thr": 0.5}
    best_inner_probs = _apply_blend(member_probs, np.ones(m, dtype=np.float64) / m, "prob")

    cand_weights = [np.eye(m)[i] for i in range(m)]
    cand_weights.append(np.ones(m, dtype=np.float64) / m)
    for i in range(m):
        for j in range(i + 1, m):
            for wi in (0.2, 0.35, 0.5, 0.65, 0.8):
                v = np.zeros(m, dtype=np.float64)
                v[i], v[j] = wi, 1.0 - wi
                cand_weights.append(v)

    for mode in ("prob", "logit"):
        best_mode_key = (-1e18, -1e18)
        best_mode_w = np.ones(m, dtype=np.float64) / m
        best_ll_key = (-1e18, -1e18)
        best_ll_w = np.ones(m, dtype=np.float64) / m
        for w in cand_weights:
            p_b = _apply_blend(member_probs, w, mode)
            k = _score_pair(y_idx, p_b, classes)
            if k > best_mode_key:
                best_mode_key, best_mode_w = k, w.copy()
            lk = (k[1], k[0])
            if lk > best_ll_key:
                best_ll_key, best_ll_w = lk, w.copy()
        for kind, init_w, start_k in (("metric", best_mode_w, best_mode_key), ("logloss", best_ll_w, best_ll_key)):
            w_curr = init_w.copy()
            curr_k = start_k
            for step in (0.1, 0.05, 0.02):
                improved = True
                while improved:
                    improved = False
                    for i in range(m):
                        for j in range(m):
                            if i == j or w_curr[j] < step - 1e-12:
                                continue
                            w_try = w_curr.copy()
                            w_try[i] += step
                            w_try[j] = max(0.0, w_try[j] - step)
                            w_try /= w_try.sum()
                            raw_k = _score_pair(y_idx, _apply_blend(member_probs, w_try, mode), classes)
                            cmp_k = raw_k if kind == "metric" else (raw_k[1], raw_k[0])
                            if cmp_k > curr_k:
                                curr_k, w_curr, improved = cmp_k, w_try, True
            p_cand = _apply_blend(member_probs, w_curr, mode)
            cand_key = _score_pair(y_idx, p_cand, classes)
            if cand_key > best_key:
                best_key = cand_key
                best_cfg = {"type": "blend", "mode": mode, "weights": w_curr.tolist(), "thr": 0.5}
                best_inner_probs = p_cand

    if len(np.unique(y_idx)) >= 2:
        for c_val in (0.1, 0.5, 1.0):
            oof_stack = np.zeros((len(y_idx), n_cls), dtype=np.float64)
            ok_inner = True
            for itr, iva in inner_splits:
                if len(np.unique(y_idx[itr])) < 2:
                    ok_inner = False
                    break
                clf, _ = _fit_stacker([p[itr] for p in member_probs], y_idx[itr], n_cls, c_val, seed)
                oof_stack[iva] = _predict_stacker(clf, n_cls, [p[iva] for p in member_probs])
            if ok_inner:
                oof_stack = _norm_probs(oof_stack)
                k = _score_pair(y_idx, oof_stack, classes)
                if k > best_key:
                    best_key = k
                    best_cfg = {"type": "stack", "C": c_val, "thr": 0.5}
                    best_inner_probs = oof_stack

    best_thr = 0.5
    if n_cls == 2 and METRIC in {"accuracy", "balanced_accuracy", "f1_binary", "f1_macro", "f1_weighted"}:
        base_score = compute_metric(y_idx, y_prob=best_inner_probs, metric=METRIC)
        best_thr_score = base_score
        for thr in np.linspace(0.40, 0.60, 41):
            p_adj = _apply_thr(best_inner_probs, float(thr))
            sc = compute_metric(y_idx, y_prob=p_adj, metric=METRIC)
            if sc > best_thr_score + 1e-9:
                best_thr_score = sc
                best_thr = float(thr)
        if best_thr_score < base_score + 0.001:
            best_thr = 0.5
    best_cfg["thr"] = best_thr
    return best_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "predict"])
    ap.add_argument("--dev-dir")
    ap.add_argument("--data-dir")
    ap.add_argument("--artifacts-dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=3102)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.mode == "train":
        _, y, folds, splits = load_dev_dataset(args.dev_dir)
        classes = splits["classes"]
        y_idx, _ = encode_labels(y, classes=classes)
        n_cls = len(classes)

        members_base = Path(__file__).resolve().parent / "model_artifacts" / "members"
        if not members_base.exists():
            members_base = out / "model_artifacts" / "members"
        member_probs = [_norm_probs(np.load(members_base / nid / "oof_probs.npy", allow_pickle=False)) for nid in MEMBER_IDS]

        oof_probs = np.zeros((len(y_idx), n_cls), dtype=np.float32)
        fold_scores = []
        fold_metas = {}
        for f in sorted(set(folds.tolist())):
            tr, va = folds != f, folds == f
            cfg = _select_inner_strategy([p[tr] for p in member_probs], y_idx[tr], classes, args.seed + int(f))
            thr = float(cfg.get("thr", 0.5))
            if cfg["type"] == "stack":
                clf, _ = _fit_stacker([p[tr] for p in member_probs], y_idx[tr], n_cls, cfg["C"], args.seed + int(f))
                pred_va = _apply_thr(_predict_stacker(clf, n_cls, [p[va] for p in member_probs]), thr)
                fold_metas[int(f)] = {"type": "stack", "clf": clf, "n_classes": n_cls, "thr": thr}
            else:
                w = np.asarray(cfg["weights"], dtype=np.float64)
                mode = cfg.get("mode", "prob")
                pred_va = _apply_thr(_apply_blend([p[va] for p in member_probs], w, mode), thr)
                fold_metas[int(f)] = {"type": "blend", "mode": mode, "weights": w.tolist(), "thr": thr}
            oof_probs[va] = pred_va.astype(np.float32)
            fold_scores.append(compute_metric(y_idx[va], y_prob=pred_va, metric=METRIC))

        active_ids = [
            nid for j, nid in enumerate(MEMBER_IDS)
            if any(m["type"] == "stack" or m["weights"][j] > 1e-6 for m in fold_metas.values())
        ] or [MEMBER_IDS[0]]

        art_dir = out / "model_artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        with (art_dir / "ensemble_meta.pkl").open("wb") as fh:
            pickle.dump({"member_ids": MEMBER_IDS, "active_ids": active_ids, "fold_metas": fold_metas}, fh)
        (art_dir / "classes.json").write_text(json.dumps(classes))
        (art_dir / "task_spec.json").write_text(json.dumps(splits["task_spec"]))

        oof_preds = np.asarray([classes[i] for i in np.argmax(oof_probs, axis=1)])
        np.save(out / "oof_probs.npy", oof_probs, allow_pickle=False)
        np.save(out / "oof_preds.npy", oof_preds, allow_pickle=False)
        cv_score = compute_metric(y_idx, y_prob=oof_probs, metric=METRIC)
        (out / "metrics.json").write_text(json.dumps({"cv_score": float(cv_score), "fold_scores": fold_scores, "classes": classes}))
    else:
        art_dir = Path(args.artifacts_dir)
        classes = json.loads((art_dir / "classes.json").read_text())
        meta = pickle.loads((art_dir / "ensemble_meta.pkl").read_bytes())
        member_ids = meta["member_ids"]
        active_set = set(meta["active_ids"])
        fold_metas = meta["fold_metas"]

        probs_by_id = {}
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for nid in member_ids:
                if nid not in active_set:
                    continue
                m_dir = art_dir / "members" / nid
                m_out = td_path / f"out_{nid}"
                m_out.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [
                        sys.executable,
                        str((m_dir / "solution.py").resolve()),
                        "--mode", "predict",
                        "--data-dir", str(Path(args.data_dir).resolve()),
                        "--artifacts-dir", str((m_dir / "model_artifacts").resolve()),
                        "--out-dir", str(m_out.resolve()),
                    ],
                    check=True,
                )
                probs_by_id[nid] = _norm_probs(np.load(m_out / "probs.npy", allow_pickle=False))

        sample_p = next(iter(probs_by_id.values()))
        full_probs_list = [probs_by_id.get(nid, np.full_like(sample_p, 1.0 / len(classes))) for nid in member_ids]
        fold_preds = []
        for fmeta in fold_metas.values():
            thr = float(fmeta.get("thr", 0.5))
            if fmeta["type"] == "stack":
                fold_preds.append(_apply_thr(_predict_stacker(fmeta["clf"], fmeta["n_classes"], full_probs_list), thr))
            else:
                w = np.asarray(fmeta["weights"], dtype=np.float64)
                mode = fmeta.get("mode", "prob")
                fold_preds.append(_apply_thr(_apply_blend(full_probs_list, w, mode), thr))
        final_probs = _norm_probs(np.mean(fold_preds, axis=0)).astype(np.float32)
        final_preds = np.asarray([classes[i] for i in np.argmax(final_probs, axis=1)])
        save_prediction_bundle(args.out_dir, final_preds, final_probs, classes)


if __name__ == "__main__":
    main()
