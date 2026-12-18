# Member B feature contract

**Unit:** one row per frozen utterance, exact audio_path order and split, labels
0=correct / 1=mispronounced. The labels are word-level. The table contains
all 4,841 rows; the 3,257 rows without an H/S target are retained (contrast
is empty), and H+S remains one row, avoiding duplicated labels. C should
predeclare whether to train on all words or the target-bearing subset and
report H and S separately with H+S included in both. No rows are silently dropped.

**Reference:** deterministic, hand-curated isolated-word MSA lexicon in
member_b/phonemes.py (100 words); this is canonical prompt text, not an
actual pronunciation annotation. Halabi-style target tokens H=ح, h=ه,
S=ص, s=س. Case is preserved. Geminate and emphatic-vowel variants are
normalized for edit comparison. Short-vowel differences do not drive the
target alignment: a consonant-only Levenshtein alignment of the canonical
reference and CTC greedy token spans locates target frames. This is
**CTC greedy + edit alignment**, not forced CTC Viterbi alignment.
The canonical-reference PER is an approximate diagnostic, not true ASR PER
on human phonetic transcriptions. The lexicon needs linguistic review.

**Baseline:** if H or S target phones occur, predict mismatch if any
target occurrence is substituted/deleted; if no H/S target occurs,
use any consonant edit as the fallback word-level mismatch rule. The
baseline score p_mis = 1 - p_correct is an uncalibrated confidence proxy
for ROC/PR, not a probability of a human pronunciation error. On H+S
or repeated targets, the row's feature values come from the target
with the worst p_correct - p_competitor margin, with earliest position
as tie breaker. For no-target words, use the weakest aligned canonical
consonant and its strongest alternative consonant. If a deletion has no
span, posterior features use the gap between adjacent aligned spans;
if the gap is empty, use the nearest frame; align_ok=0 and target_frames=0.

| Column | Calculation |
|---|---|
| p_correct | Mean frame softmax posterior mass for normalized expected phone across selected span (sum singleton/geminate variants). |
| p_competitor | Same posterior mass for paired H/h or S/s; strongest alternative consonant if no target. |
| margin | p_correct - p_competitor. |
| ratio | p_correct / (p_competitor + 1e-8). |
| max_confidence | Mean of per-frame maximum softmax value within selected span. |
| entropy | Mean Shannon entropy in nats across selected frames (includes blank). |
| mean_neighbour_confidence | Mean posterior of adjacent decoded phone spans, 0 if unavailable. |
| align_ok | 1 if canonical phone aligned to a decoded span, 0 for deletion. |
| n_del | Consonant deletions within one reference token of the selected phone. |
| n_ins | Consonant insertions within one hypothesis token of the selected phone, 0 if no span. |
| n_sub | Consonant substitutions within one reference token of the selected phone. |
| target_frames | Number of decoded frames assigned to selected phone; 0 for deletion. |
| rel_position | Canonical phone index / max(1, reference length - 1). |
| duration_sec | Preprocessed audio sample count / 16000. |
| num_frames | True unpadded CTC logit frame count. |
| energy | Mean squared peak-normalized waveform, not an SNR estimate. |

Only these 16 columns are model features. Metadata (label, split,
speaker_id, contrast, audio_path) must never enter the classifier as
uncontrolled numeric features. Fit scalers on train only. The row-level
feature function accepts audio, canonical text, logits and model vocabulary,
not label or split.

**Inference**: pinned model revision, eval mode and frozen parameters,
float32, attention-mask-aware batched inference. Logits are stored privately
under data/_logits, and not committed. Cache keys include audio content,
model revision, preprocessing version and device. Batch inference timing
is amortized per clip, not a single-request demo latency measurement.

**Evaluation**: baseline metrics on train/validation by default; test
features and fixed predictions may be cached without reading test metrics.
Only Member C evaluates test after all choices are frozen. No licence
declared for the working corpus; use only for local pipeline bring-up
and do not redistribute raw audio or per-recording derived artifacts
without permission. Results must be labelled provisional.
