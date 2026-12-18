import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    confusion_matrix, log_loss,
    precision_recall_curve, roc_curve, auc
)

warnings.filterwarnings("ignore")

TARGETS = ["H", "E"]

BASE_FEATURES = [
    "p_expected", "p_expected_max", "gop", "p_competitor",
    "margin", "log_ratio", "p_pair", "p_expected_win",
    "p_other_win", "blank_win", "max_conf", "entropy",
    "neighbor_conf", "align_ok", "span_frames", "win_frames",
    "near_ins", "near_del", "near_sub", "rel_pos",
    "duration_sec", "num_frames", "noise_ratio", "utt_align_ll"
]

def load_target_data(df, target):
    feat_cols = [f"{target}__{f}" for f in BASE_FEATURES]
    label_col = f"label__{target}"
    base_col = f"baseline__{target}"

    sub = df.dropna(subset=[label_col]).copy()
    sub[label_col] = sub[label_col].astype(int)
    sub[base_col] = sub[base_col].astype(int)

    splits = {}
    for s in ["train", "val", "test"]:
        d = sub[sub["split"] == s]
        splits[s] = {
            "X": d[feat_cols].values,
            "y": d[label_col].values,
            "base": d[base_col].values,
            "groups": d["speaker_id"].values,
            "utt_id": d["utt_id"].values,
            "df": d
        }
    return splits, feat_cols


def make_logreg(C=1.0, max_iter=1000):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=C, class_weight="balanced", max_iter=max_iter, random_state=42
        ))
    ])


def make_mlp(hidden=(64, 32), alpha=1e-2, lr=1e-3):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=hidden,
            alpha=alpha,
            learning_rate_init=lr,
            max_iter=1,
            warm_start=True,
            random_state=42
        ))
    ])


def eval_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    frr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_err": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision_err": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_err": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "FRR": float(frr),
        "n": int(len(y_true)),
        "n_err": int(y_true.sum()),
        "confusion_matrix": cm.tolist()
    }


def run_for_target(df, target, out_dir):
    os.makedirs(os.path.join(out_dir, "curves"), exist_ok=True)
    splits, feat_cols = load_target_data(df, target)
    X_tr, y_tr, g_tr = splits["train"]["X"], splits["train"]["y"], splits["train"]["groups"]
    X_va, y_va, b_va = splits["val"]["X"], splits["val"]["y"], splits["val"]["base"]
    X_te, y_te, b_te = splits["test"]["X"], splits["test"]["y"], splits["test"]["base"]

    # 1) Hyperparameter Sweep (LogReg C)
    Cs = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    sweep_f1 = []
    best_c, best_lr_f1 = 1.0, -1.0
    for c in Cs:
        m = make_logreg(C=c)
        m.fit(X_tr, y_tr)
        p_va = m.predict_proba(X_va)[:, 1]
        f1 = f1_score(y_va, (p_va >= 0.5).astype(int), average="macro", zero_division=0)
        sweep_f1.append(f1)
        if f1 > best_lr_f1:
            best_lr_f1, best_c = f1, c

    plt.figure(figsize=(6, 4))
    plt.semilogx(Cs, sweep_f1, marker="o")
    plt.title(f"[{target}] Hyperparameter Sweep (LogReg C)")
    plt.xlabel("C (log scale)")
    plt.ylabel("Val Macro-F1")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(out_dir, "curves", f"{target}_sweep_C.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 2) MLP Training Curves (Loss + Val Macro-F1 per epoch)
    mlp = make_mlp(hidden=(64, 32), alpha=0.05, lr=1e-3)
    epochs = 60
    tr_losses, va_losses, va_f1s = [], [], []
    best_epoch, best_mlp_f1 = 0, -1.0
    best_va_probs = None

    for ep in range(1, epochs + 1):
        mlp.fit(X_tr, y_tr)
        p_tr = mlp.predict_proba(X_tr)[:, 1]
        p_va = mlp.predict_proba(X_va)[:, 1]
        tr_losses.append(log_loss(y_tr, p_tr, labels=[0, 1]))
        va_losses.append(log_loss(y_va, p_va, labels=[0, 1]))
        f1 = f1_score(y_va, (p_va >= 0.5).astype(int), average="macro", zero_division=0)
        va_f1s.append(f1)
        if f1 > best_mlp_f1:
            best_mlp_f1 = f1
            best_epoch = ep
            best_va_probs = p_va.copy()

    plt.figure(figsize=(6, 4))
    plt.plot(range(1, epochs + 1), tr_losses, label="Train Loss")
    plt.plot(range(1, epochs + 1), va_losses, label="Val Loss")
    plt.title(f"[{target}] Loss Curve (MLP)")
    plt.xlabel("Epoch")
    plt.ylabel("Log Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(out_dir, "curves", f"{target}_loss_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(range(1, epochs + 1), va_f1s, label="Val Macro-F1")
    plt.axvline(best_epoch, color="r", linestyle="--", label=f"Best Epoch={best_epoch}")
    plt.title(f"[{target}] Val Macro-F1 per Epoch (MLP)")
    plt.xlabel("Epoch")
    plt.ylabel("Macro-F1")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(out_dir, "curves", f"{target}_f1_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 3) Learning Curve
    fracs = [0.1, 0.25, 0.5, 0.75, 1.0]
    lc_mean, lc_std = [], []
    gkf = GroupKFold(n_splits=3)
    for fr in fracs:
        fold_scores = []
        for tr_idx, _ in gkf.split(X_tr, y_tr, groups=g_tr):
            n_sub = max(10, int(len(tr_idx) * fr))
            idx = tr_idx[:n_sub]
            if len(np.unique(y_tr[idx])) < 2:
                continue
            m = make_logreg(C=best_c)
            m.fit(X_tr[idx], y_tr[idx])
            p_v = m.predict_proba(X_va)[:, 1]
            fold_scores.append(f1_score(y_va, (p_v >= 0.5).astype(int), average="macro", zero_division=0))
        lc_mean.append(np.mean(fold_scores) if fold_scores else 0.0)
        lc_std.append(np.std(fold_scores) if fold_scores else 0.0)

    plt.figure(figsize=(6, 4))
    plt.errorbar([f * 100 for f in fracs], lc_mean, yerr=lc_std, marker="o", capsize=4)
    plt.title(f"[{target}] Learning Curve (LogReg C={best_c})")
    plt.xlabel("Training Data (%)")
    plt.ylabel("Val Macro-F1 (mean ± std)")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(out_dir, "curves", f"{target}_learning_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # اختيار أفضل موديل على Validation
    lr_best = make_logreg(C=best_c).fit(X_tr, y_tr)
    p_va_lr = lr_best.predict_proba(X_va)[:, 1]
    if best_lr_f1 >= best_mlp_f1:
        chosen_name = f"LogReg(C={best_c})"
        chosen_model = lr_best
        p_va_chosen = p_va_lr
    else:
        chosen_name = f"MLP(best_ep={best_epoch})"
        chosen_model = mlp
        p_va_chosen = best_va_probs

    # 4) Threshold Curve
    thresholds = np.linspace(0.1, 0.9, 81)
    th_f1s = [f1_score(y_va, (p_va_chosen >= t).astype(int), average="macro", zero_division=0) for t in thresholds]
    best_th = float(thresholds[int(np.argmax(th_f1s))])

    plt.figure(figsize=(6, 4))
    plt.plot(thresholds, th_f1s, label="Val Macro-F1")
    plt.axvline(best_th, color="r", linestyle="--", label=f"Best th={best_th:.2f}")
    plt.title(f"[{target}] Threshold Curve (Val) - {chosen_name}")
    plt.xlabel("Decision Threshold")
    plt.ylabel("Macro-F1")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(out_dir, "curves", f"{target}_threshold_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 5) PR + ROC Curves
    prec, rec, _ = precision_recall_curve(y_va, p_va_chosen)
    pr_auc = auc(rec, prec)
    fpr, tpr, _ = roc_curve(y_va, p_va_chosen)
    roc_auc = auc(fpr, tpr)

    base_prec = precision_score(y_va, b_va, zero_division=0)
    base_rec = recall_score(y_va, b_va, zero_division=0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(rec, prec, label=f"Improved (PR-AUC={pr_auc:.3f})")
    axes[0].scatter([base_rec], [base_prec], color="red", s=60, label="Baseline")
    axes[0].set_title(f"[{target}] PR Curve (Val)")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(fpr, tpr, label=f"Improved (ROC-AUC={roc_auc:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[1].set_title(f"[{target}] ROC Curve (Val)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.savefig(os.path.join(out_dir, "curves", f"{target}_pr_roc.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 6) تقييم Test
    p_te_chosen = chosen_model.predict_proba(X_te)[:, 1]
    y_te_pred = (p_te_chosen >= best_th).astype(int)

    val_base = eval_metrics(y_va, b_va)
    val_imp = eval_metrics(y_va, (p_va_chosen >= best_th).astype(int))
    test_base = eval_metrics(y_te, b_te)
    test_imp = eval_metrics(y_te, y_te_pred)

    preds_df = pd.DataFrame({
        "utt_id": splits["test"]["utt_id"],
        "speaker_id": splits["test"]["groups"],
        "y_true": y_te,
        "y_baseline": b_te,
        "prob_improved": p_te_chosen,
        "y_improved": y_te_pred
    })
    preds_df.to_csv(os.path.join(out_dir, f"preds_test_{target}.csv"), index=False)

    return {
        "target": target,
        "chosen_model": chosen_name,
        "best_C": best_c,
        "best_mlp_epoch": best_epoch,
        "best_threshold_val": best_th,
        "val_baseline": val_base,
        "val_improved": val_imp,
        "test_baseline": test_base,
        "test_improved": test_imp,
        "delta_macro_f1_test_pp": round((test_imp["macro_f1"] - test_base["macro_f1"]) * 100, 2)
    }


def main():
    out_dir = "runs/exp01_baseline_vs_clf"
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_parquet("data/features.parquet")
    results = {}
    for t in TARGETS:
        print(f"=== Running Target: {t} ===")
        res = run_for_target(df, t, out_dir)
        results[t] = res
        print(f"  Model: {res['chosen_model']} | Th(val): {res['best_threshold_val']:.2f}")
        print(f"  VAL  Macro-F1: Base={res['val_baseline']['macro_f1']:.3f} -> Imp={res['val_improved']['macro_f1']:.3f}")
        print(f"  TEST Macro-F1: Base={res['test_baseline']['macro_f1']:.3f} -> Imp={res['test_improved']['macro_f1']:.3f} ({res['delta_macro_f1_test_pp']:+.2f} pp)")

    with open(os.path.join(out_dir, "metrics_test.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone! Saved all curves and metrics to {out_dir}/")


if __name__ == "__main__":
    main()
