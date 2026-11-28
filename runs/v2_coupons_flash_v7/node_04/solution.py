import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from superagent.runtime_utils import (
    load_dev_dataset,
    load_predict_inputs,
    save_prediction_bundle,
    pick_best_device,
)

ORDINAL_MAPS = {
    "income": ["$12500 - $24999", "$25000 - $37499", "$37500 - $49999",
               "$50000 - $62499", "$62500 - $74999", "$75000 - $87499",
               "$87500 - $99999", "$100000+", "Less than $12500"],
    "Bar": ["never", "less1", "1~3", "4~8", "gt8"],
    "CoffeeHouse": ["never", "less1", "1~3", "4~8", "gt8"],
    "CarryAway": ["never", "less1", "1~3", "4~8", "gt8"],
    "RestaurantLessThan20": ["never", "less1", "1~3", "4~8", "gt8"],
    "Restaurant20To50": ["never", "less1", "1~3", "4~8", "gt8"],
    "age": ["21", "26", "31", "36", "41", "46", "50plus"],
}
NUMERIC_COLS = ["temperature", "toCoupon_GEQ15min", "toCoupon_GEQ25min",
                "direction_same", "direction_opp"]
CAT_COLS = ["time", "coupon", "expiration", "gender", "maritalStatus",
            "has_children", "education", "occupation", "income",
            "Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20",
            "Restaurant20To50", "age"]


def build_features(df):
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].astype(str).fillna("__MISSING__").replace("nan", "__MISSING__")
    num = pd.DataFrame(index=df.index)
    for c in NUMERIC_COLS:
        num[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    t = df["time"].map({"7AM": 7, "10AM": 10, "2PM": 14, "6PM": 18})
    num["t_hour"] = t.fillna(12).astype(float)
    num["t_sin"] = np.sin(2 * np.pi * num["t_hour"] / 24.0)
    num["t_cos"] = np.cos(2 * np.pi * num["t_hour"] / 24.0)
    exp_h = df["expiration"].map({"2h": 2, "1d": 24}).fillna(12)
    num["exp_h"] = exp_h.astype(float)
    num["exp_x_coupon_2h"] = (df["expiration"] == "2h").astype(float) * (df["coupon"] == "Coffee House").astype(float)
    num["exp_x_coupon_rest"] = (df["expiration"] == "2h").astype(float) * (df["coupon"].str.contains("Restaurant", na=False)).astype(float)
    for c, cats in ORDINAL_MAPS.items():
        num[c + "_o"] = df[c].map({v: i for i, v in enumerate(cats)}).fillna(-1).astype(float)
    num["dist_sum"] = num["toCoupon_GEQ15min"] + num["toCoupon_GEQ25min"]
    num["dir_combo"] = num["direction_same"] * 2 + num["direction_opp"]
    df["coupon_x_exp"] = df["coupon"] + "|" + df["expiration"]
    df["occ_x_inc"] = df["occupation"] + "|" + df["income"]
    df["time_x_coup"] = df["time"] + "|" + df["coupon"]
    df["has_child_mar"] = df["has_children"] + "|" + df["maritalStatus"]
    cat_cols = CAT_COLS + ["coupon_x_exp", "occ_x_inc", "time_x_coup", "has_child_mar"]
    cat_df = df[cat_cols].copy()
    for c in cat_cols:
        cat_df[c] = cat_df[c].fillna("__MISSING__").astype(str)
    return num.astype(np.float32), cat_df


def encode_cats(train_cat, other_cats_list):
    cardinalities, codes_train, codes_others = [], [], [[] for _ in other_cats_list]
    for c in train_cat.columns:
        uniq = pd.Index(sorted(train_cat[c].unique().tolist()))
        mapping = {v: i + 1 for i, v in enumerate(uniq)}
        cardinalities.append(len(uniq) + 1)
        codes_train.append(train_cat[c].map(mapping).fillna(0).astype(np.int64).values)
        for j, oc in enumerate(other_cats_list):
            codes_others[j].append(oc[c].map(mapping).fillna(0).astype(np.int64).values)
    return (cardinalities,
            np.stack(codes_train, axis=1),
            [np.stack(co, axis=1) for co in codes_others])


class ResBlock(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, d), nn.BatchNorm1d(d), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(d, d), nn.BatchNorm1d(d),
        )
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(x + self.net(x))


class TabResNet(nn.Module):
    def __init__(self, card, n_num, emb_dims, hidden, dropout):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(card, emb_dims)])
        in_dim = sum(emb_dims) + n_num
        self.input_ln = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.Sequential(
            ResBlock(hidden, dropout), ResBlock(hidden, dropout), ResBlock(hidden, dropout)
        )
        self.head = nn.Linear(hidden, 2)

    def forward(self, xc, xn):
        e = [emb(xc[:, i]) for i, emb in enumerate(self.embs)]
        x = torch.cat(e + [xn], dim=1)
        x = self.input_ln(x)
        x = torch.relu(self.proj(x))
        x = self.blocks(x)
        return self.head(x)


def train_one_fold(Xn_tr, Xc_tr, y_tr, Xn_va, Xc_va, y_va, card, device, seed, epochs=30,
                   batch=256, accum=2, lr=2e-3, patience=6):
    torch.manual_seed(seed)
    np.random.seed(seed)
    hidden = 128
    emb_dims = [min(32, max(4, int(round(1.6 * c ** 0.56)))) for c in card]
    model = TabResNet(card, Xn_tr.shape[1], emb_dims, hidden, dropout=0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.02)
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=False)

    n = len(Xn_tr)
    best_acc, best_state = -1.0, None
    all_idx = np.arange(n)
    for ep in range(epochs):
        model.train()
        np.random.shuffle(all_idx)
        opt.zero_grad()
        for bi, i in enumerate(range(0, n, batch)):
            idx = all_idx[i:i + batch]
            if len(idx) < 2:
                continue
            xc = torch.from_numpy(Xc_tr[idx]).to(device, non_blocking=True)
            xn = torch.from_numpy(Xn_tr[idx]).to(device, non_blocking=True)
            yb = torch.from_numpy(np.asarray(y_tr[idx], dtype=np.int64)).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(xc, xn)
                loss = loss_fn(logits.float(), yb) / accum
            loss.backward()
            if (bi + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
        sched.step()
        model.eval()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            xc_v = torch.from_numpy(Xc_va).to(device)
            xn_v = torch.from_numpy(Xn_va).to(device)
            preds = []
            for i in range(0, len(Xc_va), 1024):
                logits = model(xc_v[i:i + 1024], xn_v[i:i + 1024])
                preds.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        probs = np.concatenate(preds, axis=0)
        acc = accuracy_score(y_va, probs.argmax(1))
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_probs = probs
            bad = 0
        else:
            bad = getattr(model, "_bad", 0) + 1
            model._bad = bad
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        xc_v = torch.from_numpy(Xc_va).to(device)
        xn_v = torch.from_numpy(Xn_va).to(device)
        preds = []
        for i in range(0, len(Xc_va), 1024):
            logits = model(xc_v[i:i + 1024], xn_v[i:i + 1024])
            preds.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return model, np.concatenate(preds, axis=0)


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
    device = torch.device(pick_best_device())

    if args.mode == "train":
        X, y, folds, splits = load_dev_dataset(args.dev_dir)
        y = np.asarray(y).astype(np.int64)
        folds = np.asarray(folds)
        classes = list(splits["classes"])
        num_df, cat_df = build_features(X)
        num_all = num_df.values
        classes_arr = np.array(classes)
        y_enc = np.searchsorted(classes_arr, y) if not np.array_equal(np.sort(classes), np.arange(len(classes))) else y.astype(np.int64)

        art = out_dir / "model_artifacts"
        art.mkdir(parents=True, exist_ok=True)
        n_classes = len(classes)
        oof_probs = np.zeros((len(y), n_classes), dtype=np.float32)
        fold_scores = []
        for fold in np.unique(folds):
            tr = np.where(folds != fold)[0]
            va = np.where(folds == fold)[0]
            sc = StandardScaler()
            Xn_tr = sc.fit_transform(num_all[tr]).astype(np.float32)
            Xn_va = sc.transform(num_all[va]).astype(np.float32)
            card, Xc_tr, (Xc_va,) = encode_cats(cat_df.iloc[tr], [cat_df.iloc[va]])
            model, probs = train_one_fold(
                Xn_tr, Xc_tr, y_enc[tr], Xn_va, Xc_va, y_enc[va],
                card, device, seed=args.seed + int(fold),
            )
            pred_idx = probs.argmax(1)
            fold_scores.append(float(accuracy_score(y_enc[va], pred_idx)))
            for ci, c in enumerate(classes_arr):
                oof_probs[va, ci] = probs[:, ci]
            torch.save({
                "state_dict": model.state_dict(),
                "card": card,
                "n_num": Xn_tr.shape[1],
                "scaler_mean": sc.mean_, "scaler_scale": sc.scale_,
            }, art / f"fold_{int(fold)}.pt")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        oof_preds_idx = oof_probs.argmax(1)
        oof_preds = classes_arr[oof_preds_idx]
        cv_score = float(accuracy_score(y, oof_preds))
        np.save(out_dir / "oof_probs.npy", oof_probs.astype(np.float32))
        np.save(out_dir / "oof_preds.npy", oof_preds)
        (out_dir / "metrics.json").write_text(json.dumps({
            "cv_score": cv_score, "fold_scores": fold_scores, "classes": classes,
        }))
        (art / "classes.json").write_text(json.dumps(classes))
        (art / "task_spec.json").write_text(json.dumps(splits["task_spec"]))
        print(f"CV: {cv_score:.4f} folds={fold_scores}")

    else:
        art = Path(args.artifacts_dir)
        classes = json.loads((art / "classes.json").read_text())
        task_spec = json.loads((art / "task_spec.json").read_text())
        X_test = load_predict_inputs(args.data_dir, task_spec)
        num_df, cat_df = build_features(X_test)
        num_all = num_df.values
        fold_files = sorted(art.glob("fold_*.pt"))
        all_probs = []
        for ff in fold_files:
            state = torch.load(ff, map_location=device, weights_only=False)
            card = state["card"]
            n_num = state["n_num"]
            scaler_mean = state["scaler_mean"]
            scaler_scale = state["scaler_scale"]
            Xn = ((num_all - scaler_mean) / scaler_scale).astype(np.float32)
            # encode with a single "self" reference to build mapping markers
            _, _, (Xc,) = encode_cats(cat_df, [cat_df])
            hidden = 128
            emb_dims = [min(32, max(4, int(round(1.6 * c ** 0.56)))) for c in card]
            model = TabResNet(card, n_num, emb_dims, hidden, dropout=0.2).to(device)
            model.load_state_dict(state["state_dict"])
            model.eval()
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                  enabled=(device.type == "cuda")):
                xc = torch.from_numpy(Xc).to(device)
                xn = torch.from_numpy(Xn).to(device)
                preds = []
                for i in range(0, len(Xc), 1024):
                    logits = model(xc[i:i + 1024], xn[i:i + 1024])
                    preds.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            all_probs.append(np.concatenate(preds, axis=0))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        probs = np.mean(all_probs, axis=0).astype(np.float32)
        classes_arr = np.array(classes)
        preds = classes_arr[probs.argmax(1)]
        save_prediction_bundle(out_dir, preds, probs, classes)
        print(f"Wrote {len(preds)} predictions")


if __name__ == "__main__":
    main()