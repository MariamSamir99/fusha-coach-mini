# Member C — classifier, training curves, evaluation

Owns the scientific claim of the project: does a light calibration layer beat
the direct-decoding baseline on unseen speakers?

## Word-corpus run (2026-12-18): `member_c/train_words.py`

```powershell
python -m member_c.train_words                 # selection on validation only
python -m member_c.train_words --final-test    # the single test evaluation (refuses a second run)
python -m member_c.train_words --report-only   # rebuild comparison.md from metrics_test.json
```

- **Input:** `data/features_targets.parquet` (one row per utterance and target contrast, 16 features)
  and `runs/baseline/preds_targets.csv`; the split hash and speaker-group disjointness are asserted.
- **Ladder, per contrast (H, S):** logistic regression (balanced, scaled, `C` swept) and an MLP
  (hidden (32), (64), (64, 32) x L2 alpha, then the learning rate; epoch loop with early stopping).
  scikit-learn's MLP has no dropout, so L2 weight decay plays that role. Selection uses validation
  average precision; the MLP replaces the LR only if it is 0.01 better.
- **Decision rule** (`member_c/decision.py`, shared with the app): threshold and abstention band
  chosen on validation.
- **Outputs in `runs/final/`:** `model_H.joblib`, `model_S.joblib`, `config.json`/`.yaml`,
  `experiments.csv`, `metrics_val.json`, `metrics_test.json`, `metrics.json`, `comparison.md`,
  `preds.csv`, `preds_val.csv`, `curves/` (7 figures per contrast) and `curves.png` (all of them),
  `TEST_EVALUATED.json`. Failure analysis: `member_c/failure_analysis_words.md`.
- **Frozen:** once `TEST_EVALUATED.json` exists, `runs/final` refuses to be overwritten. New
  experiments go to `--out runs/exp_<name>`.
- **Result:** H = MLP (64), S = LogReg (C = 0.01). Word-level macro-F1 0.420 -> 0.503 on test, from far
  fewer false rejections and fewer errors caught; full table in `runs/final/comparison.md`.
- **Validation vs test:** H scored 0.75 on validation and 0.51 on test. Split integrity was checked
  (group-disjoint, frozen hash); the gap comes from choosing model, epoch and threshold on 158
  validation rows with 23 errors. Per the rule below, test was not used to tune anything.

## Inputs

- `data/splits.csv` (Member A) — frozen split membership
- `data/features.parquet` (Member B) — one row per utterance

## Ladder of models

| Step | Model | Notes |
|---|---|---|
| 0 | Baseline | direct phone mismatch from `runs/baseline/preds.csv` |
| 1 | Logistic regression | `class_weight="balanced"`, StandardScaler inside the pipeline, `C` swept on validation |
| 2 | Small MLP | 1–2 hidden layers, 50–200 units, dropout, early stopping on validation F1 |

Fitting only ever uses the `train` split; thresholds and hyperparameters are
selected on `val`; `test` is evaluated once, at the end.

## Training curves — the week-10 deliverable

Six figures, each with the numbers stored in `metrics.json`:

1. **Loss curve** — train vs validation loss per epoch (MLP) or per iteration
   (logistic regression). Label the axis correctly: these are not epochs for LR.
2. **F1 curve** — validation macro-F1 per epoch, with the selected (early-stopped) point marked.
3. **Hyperparameter sweep** — F1 against `C` (LR) or hidden size / lr / weight decay (MLP).
4. **Learning curve** — F1 against training-set fraction (10/25/50/75/100%), mean ± std over 3 folds.
5. **Abstention curve** — F1 and coverage against the abstention threshold.
6. **PR and ROC** — baseline vs improved on validation.

## Outputs

```
runs/<exp_name>/
├── config.yaml      hypothesis + hyperparameters
├── metrics.json     all numbers used in the report
├── preds.csv        audio_path, p_mis, pred, abstain
└── curves.png       all six panels
```

Final comparison in `runs/final/metrics_test.json`:
macro-F1 per contrast, averaged macro-F1, precision/recall per class,
false-rejection rate on correct sounds, confusion matrices, and the absolute
difference (percentage points) versus baseline.

## Failure analysis

Inspect 15–20 held-out errors and classify each one:
recogniser error / alignment error / short-vowel or boundary issue /
noisy audio / genuine difficult pronunciation.

## Rules

- One test evaluation, after every decision is frozen.
- No number appears in the report unless it exists in `runs/`.
- If validation and test disagree badly (e.g. 0.95 vs 0.55), the cause is a
  leak or a feature problem: go back to Member B, do not tune harder.
- Accountability is for methodology and honest reporting, not for a positive
  result. "No improvement measured" is an acceptable outcome if reported cleanly.

## Review duty

You review Member A's split logic.
