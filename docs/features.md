# Member B — features

## Setup
- Dataset: L2-KSU, annotated utterances only. Split: PROVISIONAL speaker split (not Member A).
- Model: `Haopeng/iqra_CROTTC_conf_k3` at revision `d2a53bc27774881dea55429332b422cbd6565c7c` (WavLM Large + 2-layer Conformer, kernel 3), frozen, greedy CTC.
- IF-MDD code commit: `cca150ec4ff00e01d61a613092d1d178e661dfb2`.
- Audio: 16 kHz mono, zero mean / unit variance (`preprocess.py`). No trimming.
- Output: frame log-probabilities (71 classes, blank = 0). Class 70 has no label and stays `<unmapped:70>`.
- Target phones: ['H', 'E']. Confusable phones for `p_pair`: {'H': 'h', 'E': '<'}.

## Labels
Canonical phones are aligned to the annotated `ans` phones (Levenshtein).
- `y_true = 0` if the aligned `ans` phone equals the canonical phone, `1` if it is a substitution or a deletion.
- `baseline_pred` is the same rule with the model prediction instead of `ans`.
The label comes from the human annotation only.

## Features (`feat_cols`)
| Feature | Definition |
|---|---|
| `p_expected` | Mean posterior of the canonical phone over the frames the forced alignment gives to it. |
| `p_expected_max` | Maximum posterior of the canonical phone over the same frames. |
| `gop` | Mean log posterior of the canonical phone over the same frames (GOP-style score). |
| `p_competitor` | Highest mean posterior among the other phones (blank and drop tokens excluded) on the same frames. |
| `margin` | p_expected - p_competitor. |
| `log_ratio` | log((p_expected + eps) / (p_competitor + eps)). |
| `p_pair` | Mean posterior of the confusable phone from `pairs` (NaN when the phone has no pair). |
| `p_expected_win` | Max posterior of the canonical phone in the window between the previous and the next phone (includes blank frames; helps with spiky CTC). |
| `p_other_win` | Max posterior of any other non-blank phone in the same window. |
| `blank_win` | Mean blank posterior in the same window. |
| `max_conf` | Max over the phone frames of the frame-wise maximum posterior. |
| `entropy` | Mean frame entropy (all output classes) over the phone frames. |
| `neighbor_conf` | Mean frame-wise maximum posterior on the frames of the previous and next canonical phones. |
| `align_ok` | 1 if forced alignment gave frames to the phone, else 0 (all alignment features are NaN when 0). |
| `span_frames` | Number of frames the forced alignment gives to the phone. |
| `win_frames` | Number of frames in the window. |
| `near_ins` | Insertions next to the phone in the canon-vs-pred alignment (the phone itself is not counted). |
| `near_del` | Deletions of the previous or next canonical phone in the canon-vs-pred alignment. |
| `near_sub` | Substitutions of the previous or next canonical phone in the canon-vs-pred alignment. |
| `rel_pos` | Phone index / (number of canonical phones - 1). |
| `duration_sec` | Duration of the preprocessed audio. |
| `num_frames` | Number of CTC output frames. |
| `noise_ratio` | 20th percentile / median of the frame RMS. A noise proxy, not a calibrated SNR. |
| `utt_align_ll` | Forced-alignment log-likelihood of the canonical sequence divided by the number of frames. |

`baseline_pred`, `predicted_phone`, `actual_phone` and `y_true` are not features. Add `baseline_pred` as an input only if it is reported as stacking.

## Files
- `features_occurrences.parquet`: one row per canonical phone (`is_target` marks the targets). Preferred table for Member C.
- `features.parquet`: one row per annotated utterance, target phones only: `<phone>__<feature>`, `<phone>__n`, `label__<phone>`, `baseline__<phone>`. Features are averaged and the label is "any error", so use the occurrence table for training.
- `preds_baseline.csv`: occurrence table plus the three sequences.
- `metrics_baseline.json`, `per_by_utterance.csv`, `preprocess.py`, `member_b_manifest.json`.

## Alignments
`edit_align` (sequence level) gives the label, the baseline decision, PER and `near_*`. `ctc_align` (frame level) gives the frames of each phone. They are not interchangeable.

## Limits
- The published model scores are on Quranic data. The L2-KSU numbers here are a cross-dataset evaluation.
- The annotation → model phone map decides every label; it must be reviewed.
- Missing posterior features (`align_ok = 0`) must not be replaced by zero without a documented rule.
- The dataset is gated (CC BY-NC-ND 4.0). Do not publish audio, annotations or files derived from them.
