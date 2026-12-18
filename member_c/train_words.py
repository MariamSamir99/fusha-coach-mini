"""Member C - calibrated classifier on Member B's per-target features.

Data: data/splits.csv (Member A, frozen), data/features_targets.parquet and
runs/baseline/preds_targets.csv (Member B). One row per (utterance, contrast).

Method (same ladder as member_c/train.py on the member_b branch):
  1. logistic regression, class_weight="balanced", StandardScaler in the pipeline, C swept on val
  2. small MLP (sklearn, L2 penalty `alpha`; sklearn has no dropout), class-balanced sample
     weights, early stopping on val macro-F1, the model of the best epoch is kept
  3. the decision threshold and the abstention band are chosen on val only
  4. test is evaluated once, with --final-test, after every choice above is frozen

Run from the repo root:
  python -m member_c.train_words               # val only, no test number is computed
  python -m member_c.train_words --final-test  # the single test evaluation
"""
import argparse
import copy
import hashlib
import json
import subprocess
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, auc, confusion_matrix, f1_score, log_loss,
                             precision_recall_curve, precision_score, recall_score, roc_curve)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from member_b.extract_features import FEATURES
from member_c.decision import decide

CONTRASTS = ["H", "S"]
SEED = 42
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
LR_ITERS = [1, 2, 3, 5, 8, 13, 20, 30, 50, 100, 200, 500]
MLP_HIDDEN = [(32,), (64,), (64, 32)]
MLP_ALPHA = [1e-3, 1e-2, 1e-1]
MLP_LR = [3e-4, 1e-3, 3e-3]
MLP_EPOCHS, MLP_PATIENCE = 200, 25
MLP_MARGIN = 0.01        # the MLP replaces the LR only if its val average precision is at least 0.01 higher
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
BANDS = np.round(np.arange(0.0, 0.301, 0.01), 2)
MIN_COVERAGE = 0.85      # abstention may drop at most 15% of the validation rows
FRACTIONS = [0.1, 0.25, 0.5, 0.75, 1.0]
LC_SEEDS = [0, 1, 2]
BOOT = 1000

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# ---------------------------------------------------------------- helpers
def sha256(path, normalize_newlines=False):
    raw = Path(path).read_bytes()
    if normalize_newlines:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def macro_f1(y, p):
    return float(f1_score(y, p, labels=[0, 1], average="macro", zero_division=0))


def full_metrics(y, pred):
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {
        "n": int(len(y)), "n_err": int(y.sum()),
        "macro_f1": macro_f1(y, pred),
        "precision": [float(v) for v in precision_score(y, pred, labels=[0, 1], average=None, zero_division=0)],
        "recall": [float(v) for v in recall_score(y, pred, labels=[0, 1], average=None, zero_division=0)],
        "f1_err": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        # false rejection: a correct pronunciation flagged as an error
        "FRR": float(fp / (tn + fp)) if tn + fp else None,
        "confusion_matrix": cm.tolist(),
    }


def make_lr(C, max_iter=5000):
    return Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=max_iter,
                                                random_state=SEED))])


def best_threshold(y, p):
    scores = [macro_f1(y, (p >= t).astype(int)) for t in THRESHOLDS]
    best = max(scores)
    # ties: the threshold closest to 0.5
    t = min((t for t, s in zip(THRESHOLDS, scores) if s == best), key=lambda t: (abs(t - 0.5), t))
    return float(t), scores


def abstention_curve(y, p, t):
    rows = []
    for w in BANDS:
        keep = np.abs(p - t) >= w
        cov = float(keep.mean())
        f1 = macro_f1(y[keep], (p[keep] >= t).astype(int)) if keep.sum() and len(np.unique(y[keep])) > 1 else 0.0
        rows.append({"band": float(w), "coverage": cov, "macro_f1_covered": f1})
    ok = [r for r in rows if r["coverage"] >= MIN_COVERAGE]
    best = max(r["macro_f1_covered"] for r in ok)
    band = min(r["band"] for r in ok if r["macro_f1_covered"] == best)
    return float(band), rows


def train_mlp(Xtr, ytr, Xva, yva, hidden, alpha, lr, epochs=MLP_EPOCHS, patience=MLP_PATIENCE, seed=SEED):
    """Epoch loop with partial_fit (Adam state kept). Returns the model of the best val epoch (val average precision)."""
    scaler = StandardScaler().fit(Xtr)
    A, B = scaler.transform(Xtr), scaler.transform(Xva) if Xva is not None else None
    sw = compute_sample_weight("balanced", ytr)
    mlp = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, learning_rate_init=lr,
                        batch_size=min(64, len(ytr)), random_state=seed, shuffle=True)
    hist = {"train_loss": [], "val_loss": [], "val_macro_f1": [], "val_ap": []}
    best, best_ep, since = None, 0, 0
    best_ap = -1.0
    for ep in range(1, epochs + 1):
        mlp.partial_fit(A, ytr, sample_weight=sw, classes=[0, 1])
        hist["train_loss"].append(float(log_loss(ytr, mlp.predict_proba(A)[:, 1], labels=[0, 1])))
        if B is None:
            continue
        pv = mlp.predict_proba(B)[:, 1]
        f1 = macro_f1(yva, (pv >= 0.5).astype(int))
        hist["val_loss"].append(float(log_loss(yva, pv, labels=[0, 1])))
        hist["val_macro_f1"].append(f1)
        ap = float(average_precision_score(yva, pv))
        hist["val_ap"].append(ap)
        if ap > best_ap:
            best_ap, best_ep, best, since = ap, ep, copy.deepcopy(mlp), 0
        else:
            since += 1
            if since >= patience:
                break
    if B is None:
        best, best_ep = mlp, epochs
    pipe = Pipeline([("scaler", scaler), ("clf", best)])
    return pipe, best_ep, best_ap, hist


def bootstrap_ci(df, col_true, col_a, col_b=None, seed=SEED):
    """Speaker-group bootstrap of macro-F1 (or of the difference a - b)."""
    rng = np.random.default_rng(seed)
    groups = df["group_id"].unique()
    by = {g: df.index[df["group_id"] == g].to_numpy() for g in groups}
    vals = []
    for _ in range(BOOT):
        idx = np.concatenate([by[g] for g in rng.choice(groups, size=len(groups), replace=True)])
        s = df.loc[idx]
        if s[col_true].nunique() < 2:
            continue
        v = macro_f1(s[col_true], s[col_a])
        if col_b:
            v -= macro_f1(s[col_true], s[col_b])
        vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], len(vals)


# ---------------------------------------------------------------- data
def load(args):
    split_path = Path("data/splits.csv")
    expected = Path("data/splits.csv.sha256").read_text().strip()
    got = {sha256(split_path), sha256(split_path, True)}
    if expected not in got:
        raise RuntimeError("data/splits.csv does not match its frozen sha256")
    sp = pd.read_csv(split_path, keep_default_na=False, dtype={"speaker_id": str, "group_id": str})
    ft = pd.read_parquet(args.features)
    bp = pd.read_csv(args.baseline, keep_default_na=False, dtype={"speaker_id": str})
    d = ft.merge(sp[["audio_path", "group_id", "split", "label"]], on="audio_path", how="left",
                 suffixes=("", "_a"), validate="many_to_one")
    assert d["split_a"].notna().all(), "feature rows missing from splits.csv"
    assert (d["split"] == d["split_a"]).all() and (d["label"] == d["label_a"]).all(), "split/label drift"
    d = d.drop(columns=["split_a", "label_a"])
    d = d.merge(bp[["audio_path", "contrast", "pred", "p_mis"]].rename(
        columns={"pred": "baseline_pred", "p_mis": "baseline_p_mis"}),
        on=["audio_path", "contrast"], how="left", validate="one_to_one")
    assert d["baseline_pred"].notna().all(), "baseline predictions missing"
    # expected row count: one row per target contrast of every frozen utterance
    want = sum(len([x for x in c.split("+") if x]) for c in sp["contrast"])
    assert len(d) == want, (len(d), want)
    assert np.isfinite(d[FEATURES].to_numpy(dtype=float)).all()
    # speaker groups never cross splits
    g = d.groupby("group_id")["split"].nunique()
    assert (g == 1).all(), "a speaker group appears in two splits"
    return d.reset_index(drop=True), expected


# ---------------------------------------------------------------- one contrast
def run_contrast(d, c, out, final_test):
    cur = out / "curves"
    sub = d[d["contrast"] == c].reset_index(drop=True)
    part = {s: sub[sub["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"]}
    X = {s: part[s][FEATURES].to_numpy(float) for s in part}
    y = {s: part[s]["label"].to_numpy(int) for s in part}
    exps = []

    # 1. logistic regression sweep over C (val)
    sweep = []
    for C in C_GRID:
        m = make_lr(C).fit(X["train"], y["train"])
        pv = m.predict_proba(X["val"])[:, 1]
        r = {"model": "logreg", "C": C, "val_macro_f1@0.5": macro_f1(y["val"], (pv >= 0.5).astype(int)),
             "val_ap": float(average_precision_score(y["val"], pv)),
             "val_log_loss": float(log_loss(y["val"], pv, labels=[0, 1]))}
        sweep.append(r)
        exps.append({"contrast": c, **r})
    # selection is threshold-free (average precision): the decision threshold is tuned afterwards
    best_lr = max(sweep, key=lambda r: (r["val_ap"], -r["val_log_loss"]))
    lr_model = make_lr(best_lr["C"]).fit(X["train"], y["train"])

    # 2. logistic regression convergence (loss against solver iterations, not epochs)
    conv = []
    for k in LR_ITERS:
        m = make_lr(best_lr["C"], max_iter=k).fit(X["train"], y["train"])
        conv.append({"iterations": k,
                     "train_loss": float(log_loss(y["train"], m.predict_proba(X["train"])[:, 1], labels=[0, 1])),
                     "val_loss": float(log_loss(y["val"], m.predict_proba(X["val"])[:, 1], labels=[0, 1]))})

    # 3. MLP grid (hidden x alpha at lr 1e-3), then the learning rate for the best pair
    mlp_runs = []
    def mlp_try(h, a, l):
        pipe, ep, _, hist = train_mlp(X["train"], y["train"], X["val"], y["val"], h, a, l)
        pv = pipe.predict_proba(X["val"])[:, 1]
        r = {"model": "mlp", "hidden": list(h), "alpha": a, "lr": l, "best_epoch": ep,
             "val_macro_f1@0.5": macro_f1(y["val"], (pv >= 0.5).astype(int)), "val_ap": float(average_precision_score(y["val"], pv)),
             "val_log_loss": float(log_loss(y["val"], pv, labels=[0, 1]))}
        mlp_runs.append((r, pipe, hist))
        exps.append({"contrast": c, **r})
    for h in MLP_HIDDEN:
        for a in MLP_ALPHA:
            mlp_try(h, a, 1e-3)
    top = max(mlp_runs, key=lambda x: (x[0]["val_ap"], -x[0]["val_log_loss"]))[0]
    for l in MLP_LR:
        if l != 1e-3:
            mlp_try(tuple(top["hidden"]), top["alpha"], l)
    best_mlp, mlp_model, mlp_hist = max(mlp_runs, key=lambda x: (x[0]["val_ap"], -x[0]["val_log_loss"]))

    # 4. model family: the MLP must beat the logistic regression by MLP_MARGIN on val
    if best_mlp["val_ap"] >= best_lr["val_ap"] + MLP_MARGIN:
        chosen, model = best_mlp, mlp_model
        name = f"MLP(hidden={tuple(best_mlp['hidden'])}, alpha={best_mlp['alpha']}, lr={best_mlp['lr']}, epoch={best_mlp['best_epoch']})"
    else:
        chosen, model = best_lr, lr_model
        name = f"LogReg(C={best_lr['C']})"

    # 5. threshold and abstention band on val only
    pva = model.predict_proba(X["val"])[:, 1]
    thr, thr_scores = best_threshold(y["val"], pva)
    band, abst = abstention_curve(y["val"], pva, thr)

    # 6. learning curve: fractions of training speaker groups, 3 seeds, scored on val
    tr_groups = np.array(sorted(part["train"]["group_id"].unique()))
    lc = []
    for fr in FRACTIONS:
        scores = []
        for s in LC_SEEDS:
            rng = np.random.default_rng(SEED + s)
            for attempt in range(20):
                pick = rng.choice(tr_groups, size=max(2, int(round(fr * len(tr_groups)))), replace=False)
                msk = part["train"]["group_id"].isin(pick).to_numpy()
                if len(np.unique(y["train"][msk])) == 2:
                    break
            if chosen["model"] == "logreg":
                m = make_lr(chosen["C"]).fit(X["train"][msk], y["train"][msk])
            else:
                m, _, _, _ = train_mlp(X["train"][msk], y["train"][msk], None, None, tuple(chosen["hidden"]),
                                       chosen["alpha"], chosen["lr"], epochs=chosen["best_epoch"], seed=SEED + s)
            scores.append(float(average_precision_score(y["val"], m.predict_proba(X["val"])[:, 1])))
        lc.append({"fraction": fr, "groups": int(round(fr * len(tr_groups))), "mean": float(np.mean(scores)),
                   "std": float(np.std(scores)), "scores": [float(v) for v in scores]})

    # validation predictions with the frozen rule
    val_dec = [decide(p, thr, band) for p in pva]
    val_metrics = {
        "baseline": full_metrics(y["val"], part["val"]["baseline_pred"]),
        "improved": full_metrics(y["val"], (pva >= thr).astype(int)),
        "improved_covered": full_metrics(y["val"][[a == 0 for _, a, _ in val_dec]],
                                         [p for p, a, _ in val_dec if a == 0]),
        "coverage": float(np.mean([a == 0 for _, a, _ in val_dec])),
        "val_ap_improved": float(average_precision_score(y["val"], pva)),
        "val_ap_baseline_score": float(average_precision_score(y["val"], part["val"]["baseline_p_mis"])),
    }

    # ---------- curves (val only)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogx([r["C"] for r in sweep], [r["val_ap"] for r in sweep], marker="o")
    ax.set(title=f"[{c}] LogReg sweep", xlabel="C (log scale)", ylabel="val average precision")
    ax.grid(alpha=.3); fig.savefig(cur / f"{c}_sweep_C.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    grid = [x[0] for x in mlp_runs if x[0]["lr"] == 1e-3]
    for a in MLP_ALPHA:
        pts = [(str(tuple(r["hidden"])), r["val_ap"]) for r in grid if r["alpha"] == a]
        axes[0].plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=f"alpha={a}")
    axes[0].set(title=f"[{c}] MLP sweep: hidden size x alpha (lr=1e-3)", xlabel="hidden layers", ylabel="val average precision")
    axes[0].legend(); axes[0].grid(alpha=.3)
    lrs = sorted([x[0] for x in mlp_runs if tuple(x[0]["hidden"]) == tuple(top["hidden"]) and x[0]["alpha"] == top["alpha"]],
                 key=lambda r: r["lr"])
    axes[1].semilogx([r["lr"] for r in lrs], [r["val_ap"] for r in lrs], marker="o")
    axes[1].set(title=f"[{c}] MLP sweep: learning rate", xlabel="learning rate", ylabel="val average precision")
    axes[1].grid(alpha=.3); fig.savefig(cur / f"{c}_sweep_mlp.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    e = range(1, len(mlp_hist["train_loss"]) + 1)
    axes[0].plot(e, mlp_hist["train_loss"], label="train"); axes[0].plot(e, mlp_hist["val_loss"], label="val")
    axes[0].axvline(best_mlp["best_epoch"], color="r", ls="--", label=f"best epoch {best_mlp['best_epoch']}")
    axes[0].set(title=f"[{c}] MLP loss per epoch", xlabel="epoch", ylabel="log loss"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot([r["iterations"] for r in conv], [r["train_loss"] for r in conv], marker="o", label="train")
    axes[1].plot([r["iterations"] for r in conv], [r["val_loss"] for r in conv], marker="o", label="val")
    axes[1].set_xscale("log")
    axes[1].set(title=f"[{c}] LogReg loss per solver iteration (C={best_lr['C']})", xlabel="lbfgs iterations (not epochs)", ylabel="log loss")
    axes[1].legend(); axes[1].grid(alpha=.3)
    fig.savefig(cur / f"{c}_loss_curve.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(e, mlp_hist["val_macro_f1"], label="val macro-F1 (threshold 0.5)")
    ax.plot(e, mlp_hist["val_ap"], label="val average precision (selection metric)")
    ax.axvline(best_mlp["best_epoch"], color="r", ls="--", label=f"early-stopped epoch {best_mlp['best_epoch']}")
    ax.set(title=f"[{c}] MLP val score per epoch", xlabel="epoch", ylabel="score"); ax.legend(); ax.grid(alpha=.3)
    fig.savefig(cur / f"{c}_f1_curve.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar([r["fraction"] * 100 for r in lc], [r["mean"] for r in lc], yerr=[r["std"] for r in lc], marker="o", capsize=4)
    ax.set(title=f"[{c}] Learning curve ({name.split('(')[0]})", xlabel="training speaker groups (%)", ylabel="val average precision (mean ± std, 3 seeds)")
    ax.grid(alpha=.3); fig.savefig(cur / f"{c}_learning_curve.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(THRESHOLDS, thr_scores); axes[0].axvline(thr, color="r", ls="--", label=f"chosen {thr:.2f}")
    axes[0].set(title=f"[{c}] Decision threshold (val)", xlabel="threshold on p(mispronounced)", ylabel="macro-F1"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot([r["band"] for r in abst], [r["macro_f1_covered"] for r in abst], label="macro-F1 on answered")
    axes[1].plot([r["band"] for r in abst], [r["coverage"] for r in abst], label="coverage")
    axes[1].axhline(MIN_COVERAGE, color="grey", ls=":", label=f"min coverage {MIN_COVERAGE}")
    axes[1].axvline(band, color="r", ls="--", label=f"chosen band ±{band:.2f}")
    axes[1].set(title=f"[{c}] Abstention (val)", xlabel="abstain when |p - threshold| < band", ylabel="score"); axes[1].legend(fontsize=8); axes[1].grid(alpha=.3)
    fig.savefig(cur / f"{c}_threshold_abstention.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for lab, score in [("improved", pva), ("baseline score (1 - p_correct)", part["val"]["baseline_p_mis"].to_numpy())]:
        pr, rc, _ = precision_recall_curve(y["val"], score)
        fpr, tpr, _ = roc_curve(y["val"], score)
        axes[0].plot(rc, pr, label=f"{lab} (AP={average_precision_score(y['val'], score):.3f})")
        axes[1].plot(fpr, tpr, label=f"{lab} (AUC={auc(fpr, tpr):.3f})")
    bm = val_metrics["baseline"]
    axes[0].scatter([bm["recall"][1]], [bm["precision"][1]], color="red", zorder=5, label="baseline decision")
    cmb = np.array(bm["confusion_matrix"])
    axes[1].scatter([cmb[0, 1] / max(cmb[0].sum(), 1)], [cmb[1, 1] / max(cmb[1].sum(), 1)], color="red", zorder=5, label="baseline decision")
    axes[0].set(title=f"[{c}] PR (val)", xlabel="recall (mispronounced)", ylabel="precision"); axes[0].legend(fontsize=8); axes[0].grid(alpha=.3)
    axes[1].plot([0, 1], [0, 1], "k--", alpha=.4)
    axes[1].set(title=f"[{c}] ROC (val)", xlabel="false positive rate", ylabel="true positive rate"); axes[1].legend(fontsize=8); axes[1].grid(alpha=.3)
    fig.savefig(cur / f"{c}_pr_roc.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    res = {"contrast": c, "rows": {s: int(len(part[s])) for s in part},
           "errors": {s: int(y[s].sum()) for s in part},
           "chosen_model": name, "chosen": chosen, "best_logreg": best_lr, "best_mlp": best_mlp,
           "threshold": thr, "abstention_band": band, "val": val_metrics,
           "curves_data": {"logreg_sweep": sweep, "logreg_convergence": conv, "mlp_history": mlp_hist,
                           "learning_curve": lc, "threshold_curve": [{"threshold": float(t), "macro_f1": s} for t, s in zip(THRESHOLDS, thr_scores)],
                           "abstention_curve": abst}}

    joblib.dump({"pipeline": model, "features": FEATURES, "contrast": c, "threshold": thr, "band": band,
                 "model": name, "sklearn": sklearn.__version__}, out / f"model_{c}.joblib")

    preds_val = part["val"][["audio_path", "contrast", "text", "split", "label", "baseline_pred"]].copy()
    preds_val["p_mis"] = pva
    preds_val["pred"], preds_val["abstain"], preds_val["decision"] = zip(*val_dec)

    test = None
    if final_test:
        pte = model.predict_proba(X["test"])[:, 1]
        dec = [decide(p, thr, band) for p in pte]
        t = part["test"][["audio_path", "contrast", "text", "split", "group_id", "label", "baseline_pred"]].copy()
        t["p_mis"] = pte
        t["pred"], t["abstain"], t["decision"] = zip(*dec)
        keep = t["abstain"] == 0
        ci_imp, n_imp = bootstrap_ci(t.reset_index(drop=True), "label", "pred")
        ci_delta, n_delta = bootstrap_ci(t.reset_index(drop=True), "label", "pred", "baseline_pred")
        base = full_metrics(t["label"], t["baseline_pred"])
        imp = full_metrics(t["label"], t["pred"])
        test = {"baseline": base, "improved": imp,
                "improved_covered": full_metrics(t.loc[keep, "label"], t.loc[keep, "pred"]),
                "coverage": float(keep.mean()),
                "delta_macro_f1_pp": round((imp["macro_f1"] - base["macro_f1"]) * 100, 2),
                "improved_macro_f1_ci95": ci_imp, "delta_macro_f1_ci95": ci_delta,
                "bootstrap": {"unit": "speaker group", "resamples_used": min(n_imp, n_delta)},
                "test_ap_improved": float(average_precision_score(t["label"], t["p_mis"])),
                "test_ap_baseline_score": float(average_precision_score(t["label"], part["test"]["baseline_p_mis"]))}
        res["test"] = test
        res["test_rows"] = t.join(part["test"][FEATURES + ["baseline_p_mis"]])
    return res, preds_val, exps


def failure_analysis(rows, out_md):
    """Automatic triage of held-out errors. Not a listening test: categories are hypotheses."""
    err = rows[(rows["abstain"] == 0) & (rows["pred"] != rows["label"])].copy()
    err["confidence"] = (err["p_mis"] - err["threshold"]).abs()
    err = err.sort_values("confidence", ascending=False).head(20)

    def cat(r):
        if r["align_ok"] == 0:
            return "alignment: the target was not found in the decoded phones"
        if r["label"] == 1 and r["p_correct"] >= 0.5:
            return "recogniser heard the target as correct (label may refer to another sound in the word)"
        if r["label"] == 0 and r["p_competitor"] > r["p_correct"]:
            return "recogniser confusion with the competitor (or label noise)"
        if r["duration_sec"] < 0.45:
            return "short clip / boundary"
        return "low-confidence acoustic evidence"

    err["category"] = err.apply(cat, axis=1)
    lines = ["# Failure analysis - word corpus, held-out test (automatic triage)", "",
             "Generated by `python -m member_c.train_words --final-test`. The 20 most confident errors of the",
             "calibrated classifier (answered rows only, abstentions excluded). Categories come from the",
             "features, not from listening, so they are hypotheses to check by ear. Member A's audit",
             "(`member_a/label_findings.md`) found that only 17% of perceived errors fall on the target",
             "consonant and that the corpus over-marks errors, so label noise is a live explanation.", "",
             "| # | contrast | word | label | p(mis) | threshold | p_correct | p_competitor | align_ok | duration s | category |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, (_, r) in enumerate(err.iterrows(), 1):
        lines.append(f"| {i} | {r['contrast']} | {r['text']} | {'mispronounced' if r['label'] else 'correct'} | {r['p_mis']:.3f} | "
                     f"{r['threshold']:.2f} | {r['p_correct']:.3f} | {r['p_competitor']:.3f} | {int(r['align_ok'])} | {r['duration_sec']:.2f} | {r['category']} |")
    counts = err["category"].value_counts()
    lines += ["", "## Counts", ""] + [f"- {k}: {v}" for k, v in counts.items()]
    lines += ["", f"False positives (correct flagged): {int(((err['label'] == 0)).sum())} of {len(err)}; "
              f"false negatives (missed errors): {int((err['label'] == 1).sum())} of {len(err)}.", ""]
    Path(out_md).write_text("\n".join(lines), encoding="utf-8")


def comparison_md(summary):
    """Report table built only from metrics_test.json, so it can be regenerated without touching the test set."""
    test, word = summary["per_contrast"], summary["word_level"]
    mean = summary["mean_macro_f1"]
    rows = [(c, test[c]) for c in CONTRASTS]
    md = ["# Baseline vs calibrated classifier - held-out test (speaker-disjoint, frozen split)", "",
          "## Macro-F1 (the pre-registered metric)", "",
          "| Unit | n | errors | Baseline macro-F1 | Improved macro-F1 | Delta (pp) | 95% CI of delta (pp) | Coverage with abstention | Macro-F1 on answered |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c, t in rows:
        md.append(f"| {c} | {t['improved']['n']} | {t['improved']['n_err']} | {t['baseline']['macro_f1']:.3f} | {t['improved']['macro_f1']:.3f} | "
                  f"{t['delta_macro_f1_pp']:+.2f} | {t['delta_macro_f1_ci95'][0]*100:+.1f} .. {t['delta_macro_f1_ci95'][1]*100:+.1f} | "
                  f"{t['coverage']:.0%} | {t['improved_covered']['macro_f1']:.3f} |")
    md.append(f"| Mean of H and S | | | {mean['baseline']:.3f} | {mean['improved']:.3f} | {mean['delta_pp']:+.2f} | | | |")
    wb, wi, wc = word["baseline"], word["improved"], word["delta_macro_f1_ci95"]
    md.append(f"| **Word** | {wi['n']} | {wi['n_err']} | {wb['macro_f1']:.3f} | {wi['macro_f1']:.3f} | {word['delta_macro_f1_pp']:+.2f} | "
              f"{wc[0]*100:+.1f} .. {wc[1]*100:+.1f} | | |")
    md += ["", "## Where the gain comes from: per-class behaviour", "",
           "| Unit | FRR baseline | FRR improved | Error recall baseline | Error recall improved | Error precision baseline | Error precision improved | Error F1 baseline | Error F1 improved |",
           "|---|---|---|---|---|---|---|---|---|"]
    for name, b, i in [(c, t["baseline"], t["improved"]) for c, t in rows] + [("**Word**", wb, wi)]:
        md.append(f"| {name} | {b['FRR']:.3f} | {i['FRR']:.3f} | {b['recall'][1]:.3f} | {i['recall'][1]:.3f} | "
                  f"{b['precision'][1]:.3f} | {i['precision'][1]:.3f} | {b['f1_err']:.3f} | {i['f1_err']:.3f} |")
    md += ["", "FRR = share of correct recordings flagged as mispronounced. Error recall = share of mispronounced recordings caught.",
           "The macro-F1 gain comes from far fewer false rejections; the classifier catches fewer errors than the baseline,",
           "and the error-class F1 is lower. Both facts belong in the report.", "",
           "Threshold-free ranking (average precision on test): " + "; ".join(
               f"{c} improved {t['test_ap_improved']:.3f} vs baseline score {t['test_ap_baseline_score']:.3f}" for c, t in rows) + ".",
           "", "Models: " + "; ".join(f"{c} = {summary['models'][c]}, threshold {summary['thresholds'][c]:.2f}, "
                                      f"band ±{summary['abstention_bands'][c]:.2f}" for c in CONTRASTS),
           "", "Baseline = Member B's direct decision (target phone substituted or deleted in the greedy CTC decoding).",
           "Improved = calibrated classifier on Member B's 16 posterior/alignment features; model, threshold and band chosen on val.",
           "Word = one row per recording; a word is flagged if any of its contrast rows is flagged (H+S words have two rows).",
           "95% CIs: speaker-group bootstrap, 1000 resamples.",
           "Labels are word-level; Member A estimates positive-label precision at 0.60-0.73, which caps F1 near 0.75-0.80."]
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features_targets.parquet")
    ap.add_argument("--baseline", default="runs/baseline/preds_targets.csv")
    ap.add_argument("--out", default="runs/final")
    ap.add_argument("--final-test", action="store_true", help="evaluate the held-out test set (once)")
    ap.add_argument("--force-retest", action="store_true", help="overwrite an existing test evaluation (logged)")
    ap.add_argument("--failure-md", default="member_c/failure_analysis_words.md")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild comparison.md from metrics_test.json; trains and evaluates nothing")
    args = ap.parse_args()
    if args.report_only:
        summary = json.loads((Path(args.out) / "metrics_test.json").read_text(encoding="utf-8"))
        (Path(args.out) / "comparison.md").write_text(comparison_md(summary), encoding="utf-8")
        print("wrote", Path(args.out) / "comparison.md")
        return

    out = Path(args.out)
    marker = out / "TEST_EVALUATED.json"
    if args.final_test and marker.exists() and not args.force_retest:
        raise SystemExit(f"The test set was already evaluated ({marker}). Use --force-retest only with a logged reason.")
    if not args.final_test and marker.exists():
        raise SystemExit(f"{out} is frozen: its test set was evaluated ({marker}). "
                         "Write new experiments elsewhere, e.g. --out runs/exp_<name>.")
    (out / "curves").mkdir(parents=True, exist_ok=True)

    d, split_hash = load(args)
    results, pv_all, exps = {}, [], []
    for c in CONTRASTS:
        print(f"=== {c}", flush=True)
        r, pv, e = run_contrast(d, c, out, args.final_test)
        results[c] = r; pv_all.append(pv); exps += e
        print(f"  model {r['chosen_model']} | threshold {r['threshold']:.2f} | band {r['abstention_band']:.2f}")
        print(f"  VAL macro-F1 baseline {r['val']['baseline']['macro_f1']:.3f} -> improved {r['val']['improved']['macro_f1']:.3f}"
              f" | answered {r['val']['coverage']:.0%} at {r['val']['improved_covered']['macro_f1']:.3f}")
        if args.final_test:
            t = r["test"]
            print(f"  TEST macro-F1 baseline {t['baseline']['macro_f1']:.3f} -> improved {t['improved']['macro_f1']:.3f}"
                  f" ({t['delta_macro_f1_pp']:+.2f} pp, 95% CI of delta {t['delta_macro_f1_ci95'][0]*100:+.1f}..{t['delta_macro_f1_ci95'][1]*100:+.1f} pp)")

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = None
    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit, "split_sha256": split_hash,
        "features_sha256": sha256(args.features), "baseline_sha256": sha256(args.baseline, True),
        "features": FEATURES, "seed": SEED, "sklearn": sklearn.__version__,
        "selection": {"metric": "val average precision (threshold-free; used for C, MLP grid, early stopping and family)",
                      "mlp_must_beat_logreg_by": MLP_MARGIN,
                      "threshold": "argmax val macro-F1, ties -> closest to 0.5",
                      "abstention": f"largest val macro-F1 on answered rows with coverage >= {MIN_COVERAGE}, ties -> smallest band"},
        "contrasts": {c: {"model_file": f"model_{c}.joblib", "model": results[c]["chosen_model"],
                          "threshold": results[c]["threshold"], "abstention_band": results[c]["abstention_band"]}
                      for c in CONTRASTS},
        "test_evaluated": bool(args.final_test),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    pd.DataFrame(exps).to_csv(out / "experiments.csv", index=False)
    pd.concat(pv_all).to_csv(out / "preds_val.csv", index=False, encoding="utf-8")
    val_json = {c: {k: v for k, v in results[c].items() if k not in ("test", "test_rows")} for c in CONTRASTS}
    (out / "metrics_val.json").write_text(json.dumps(val_json, indent=2), encoding="utf-8")

    # all six figures in one file, as the README asks for curves.png
    kinds = ["loss_curve", "f1_curve", "sweep_C", "sweep_mlp", "learning_curve", "threshold_abstention", "pr_roc"]
    fig, axes = plt.subplots(len(CONTRASTS), len(kinds), figsize=(6 * len(kinds), 4.4 * len(CONTRASTS)))
    for i, c in enumerate(CONTRASTS):
        for j, k in enumerate(kinds):
            axes[i, j].imshow(plt.imread(out / "curves" / f"{c}_{k}.png")); axes[i, j].axis("off")
    fig.tight_layout(); fig.savefig(out / "curves.png", dpi=110); plt.close(fig)

    if args.final_test:
        rows = []
        for c in CONTRASTS:
            tr = results[c]["test_rows"].copy(); tr["threshold"] = results[c]["threshold"]; rows.append(tr)
        rows = pd.concat(rows, ignore_index=True)
        rows[["audio_path", "contrast", "text", "split", "label", "baseline_pred", "p_mis", "pred", "abstain", "decision"]] \
            .to_csv(out / "preds.csv", index=False, encoding="utf-8")
        failure_analysis(rows, args.failure_md)
        test = {c: results[c]["test"] for c in CONTRASTS}
        # word level (Member A's unit of prediction): a word is flagged if any of its contrast rows is flagged
        w = rows.groupby("audio_path").agg(group_id=("group_id", "first"), label=("label", "first"),
                                           pred=("pred", "max"), baseline_pred=("baseline_pred", "max")).reset_index()
        assert (rows.groupby("audio_path")["label"].nunique() == 1).all(), "a word carries two labels"
        w_ci, _ = bootstrap_ci(w, "label", "pred", "baseline_pred")
        word_level = {"baseline": full_metrics(w["label"], w["baseline_pred"]), "improved": full_metrics(w["label"], w["pred"]),
                      "delta_macro_f1_ci95": w_ci, "rule": "word flagged if any of its contrast rows is flagged (abstentions count as their raw prediction)"}
        word_level["delta_macro_f1_pp"] = round((word_level["improved"]["macro_f1"] - word_level["baseline"]["macro_f1"]) * 100, 2)
        mean_b = float(np.mean([test[c]["baseline"]["macro_f1"] for c in CONTRASTS]))
        mean_i = float(np.mean([test[c]["improved"]["macro_f1"] for c in CONTRASTS]))
        summary = {"per_contrast": test, "mean_macro_f1": {"baseline": mean_b, "improved": mean_i,
                                                           "delta_pp": round((mean_i - mean_b) * 100, 2)},
                   "thresholds": {c: results[c]["threshold"] for c in CONTRASTS},
                   "abstention_bands": {c: results[c]["abstention_band"] for c in CONTRASTS},
                   "models": {c: results[c]["chosen_model"] for c in CONTRASTS},
                   "word_level": word_level,
                   "split_sha256": split_hash, "label_note": "labels are word-level (Member A); see docs/decisions.md"}
        (out / "metrics_test.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        # README contract for runs/<exp>/metrics.json
        (out / "metrics.json").write_text(json.dumps({
            "macro_f1": mean_i,
            "precision": {c: test[c]["improved"]["precision"] for c in CONTRASTS},
            "recall": {c: test[c]["improved"]["recall"] for c in CONTRASTS},
            "per_contrast": {c: test[c]["improved"]["macro_f1"] for c in CONTRASTS},
            "threshold": {c: results[c]["threshold"] for c in CONTRASTS}}, indent=2), encoding="utf-8")
        (out / "comparison.md").write_text(comparison_md(summary), encoding="utf-8")
        marker.write_text(json.dumps({"evaluated_utc": config["created_utc"], "git_commit": commit,
                                      "forced": bool(args.force_retest)}, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
