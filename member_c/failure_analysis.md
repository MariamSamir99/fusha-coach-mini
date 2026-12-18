# Failure Analysis — Baseline vs. Improved (Provisional Splits)

## 1. Target H (ح vs. هـ) — MLP(best_ep=33), Threshold = 0.71
* **Validation:** Strong jump in Macro-F1 from **0.646 → 0.847** (+20.08 pp), cutting False Rejection Rate (FRR) in half (3.8% → 1.9%) and raising Recall from 0.286 → 0.643.
* **Test (n=64, only 7 errors):** Macro-F1 improved from **0.552 → 0.582** (**+2.93 pp**).
  * Confusion Matrix moved from `[[54, 3], [6, 1]]` to `[[56, 1], [6, 1]]`.
  * **Why Recall stayed at 0.143 (1/7):** Because the validation-selected threshold was high (**0.71**), the model became very conservative — eliminating 2 false positives (reducing FRR from 5.3% to 1.8% and doubling Precision from 0.25 to 0.50), while still missing 6/7 true errors.

## 2. Target E (ع vs. أ/ء) — LogReg(C=0.001), Threshold = 0.47
* **Validation:** Macro-F1 improved from **0.747 → 0.810** (+6.26 pp), with Recall rising from 0.415 → 0.610.
* **Test (n=165, 22 errors):** Macro-F1 dropped from **0.723 → 0.652** (**-7.13 pp**).
  * Confusion Matrix moved from `[[141, 2], [14, 8]]` to `[[132, 11], [14, 8]]`.
  * **Root cause:** Recall did **not** improve at all on test (still 8/22 = 0.364), while **False Positives jumped from 2 to 11** (FRR rose from 1.4% → 7.7%, Precision dropped from 0.80 → 0.42).
  * The threshold chosen on Val (`0.47`) was too aggressive for the unseen test speakers — causing over-flagging of correct `E` pronunciations without catching extra real errors.

## 3. Next Actions Before Final Frozen Splits
1. Wait for Member A's **frozen `splits.csv`** and re-run `train.py` (the current test set for **H** has only 7 positive errors, making Macro-F1 very noisy).
2. Add **GroupKFold threshold tuning** inside train (instead of tuning threshold on a single small validation split) to avoid over-fitting `Th` to val speakers.
3. For **Member D's demo**, note that Target **H** (`Th=0.71`) is safe to showcase with low FRR (1.8%), while Target **E** needs a more conservative threshold (closer to `0.55–0.65`) or baseline fallback to avoid false alarms.
