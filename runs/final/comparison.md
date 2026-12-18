# Baseline vs calibrated classifier - held-out test (speaker-disjoint, frozen split)

## Macro-F1 (the pre-registered metric)

| Unit | n | errors | Baseline macro-F1 | Improved macro-F1 | Delta (pp) | 95% CI of delta (pp) | Coverage with abstention | Macro-F1 on answered |
|---|---|---|---|---|---|---|---|---|
| H | 137 | 26 | 0.485 | 0.513 | +2.77 | -7.1 .. +11.1 | 95% | 0.527 |
| S | 186 | 21 | 0.374 | 0.492 | +11.89 | +4.6 .. +18.6 | 100% | 0.492 |
| Mean of H and S | | | 0.429 | 0.503 | +7.33 | | | |
| **Word** | 292 | 42 | 0.420 | 0.503 | +8.38 | +2.4 .. +13.6 | | |

## Where the gain comes from: per-class behaviour

| Unit | FRR baseline | FRR improved | Error recall baseline | Error recall improved | Error precision baseline | Error precision improved | Error F1 baseline | Error F1 improved |
|---|---|---|---|---|---|---|---|---|
| H | 0.414 | 0.126 | 0.462 | 0.154 | 0.207 | 0.222 | 0.286 | 0.182 |
| S | 0.636 | 0.194 | 0.762 | 0.190 | 0.132 | 0.111 | 0.225 | 0.140 |
| **Word** | 0.540 | 0.180 | 0.571 | 0.190 | 0.151 | 0.151 | 0.239 | 0.168 |

FRR = share of correct recordings flagged as mispronounced. Error recall = share of mispronounced recordings caught.
The macro-F1 gain comes from far fewer false rejections; the classifier catches fewer errors than the baseline,
and the error-class F1 is lower. Both facts belong in the report.

Threshold-free ranking (average precision on test): H improved 0.265 vs baseline score 0.221; S improved 0.135 vs baseline score 0.177.

Models: H = MLP(hidden=(64,), alpha=0.001, lr=0.003, epoch=9), threshold 0.72, band ±0.03; S = LogReg(C=0.01), threshold 0.62, band ±0.00

Baseline = Member B's direct decision (target phone substituted or deleted in the greedy CTC decoding).
Improved = calibrated classifier on Member B's 16 posterior/alignment features; model, threshold and band chosen on val.
Word = one row per recording; a word is flagged if any of its contrast rows is flagged (H+S words have two rows).
95% CIs: speaker-group bootstrap, 1000 resamples.
Labels are word-level; Member A estimates positive-label precision at 0.60-0.73, which caps F1 near 0.75-0.80.
