# Member B — baseline ASR, alignment, feature extraction

Turns audio into a table. Member C trains only on the table this folder
produces, so a defect here shows up later as "the model does not improve".

## Status — what was implemented

The original Colab notebook is split into numbered scripts with the same code.
Each step saves its output, so a teammate can rerun or extend one step only.

| Step | File | Needs | Writes (in `<FUSHA_PROJECT_DIR>/member_b_crottc_k3/`) |
|---|---|---|---|
| Settings | `config.py` | – | paths, model id, targets, pairs, `feat_cols` |
| Alignment functions | `alignment.py` (`edit_align`, `ctc_align`) | – | – |
| Preprocessing | `preprocess.py` | – | used by step 2 and Member D's demo |
| 1. Data | `01_prepare_data.py` | HF login | `work/ann.pkl`, `splits_provisional.csv` |
| 2. Model + inference | `02_run_baseline.py` | GPU (Colab) | `log_probs/*.npz`, `work/res.pkl`, `preds_baseline_utterances.csv` |
| 3. Features | `03_extract_features.py` | – | `features_occurrences.parquet`, `features.parquet`, `per_by_utterance.csv`, `plots/` |
| 4. Evaluation | `04_evaluate.py` | – | `metrics_baseline.json`, `preds_baseline.csv` |
| 5. Docs + checks | `05_export_docs.py` | – | `docs/features.md`, `member_b_manifest.json`, zip package |

Other files:

| Part | File |
|---|---|
| Annotation → model phone map (final, 36 symbols) | `member_b/phone_map/annotation_to_model_map.csv` |
| Symbols that still need review | `member_b/phone_map/unmapped_annotation_symbols.csv` |
| Baseline metrics + run manifest (committed copy) | `runs/baseline/metrics.json`, `runs/baseline/member_b_manifest.json` |
| Feature definitions | `docs/features.md` |
| Technical report | `member_b/report/FushaCoach_Member_B_Technical_Report.pdf` |

### How to run (Colab GPU runtime)

```
!pip -q install speechbrain==1.0.3 transformers==4.57.0 HyperPyYAML==1.2.2 soundfile scipy pyarrow "ruamel.yaml<0.19"
!huggingface-cli login            # the dataset is gated
!python member_b/01_prepare_data.py
!python member_b/02_run_baseline.py
!python member_b/03_extract_features.py
!python member_b/04_evaluate.py
!python member_b/05_export_docs.py
```

Outputs go to Google Drive (`/content/drive/MyDrive/FushaCoach`). Outside Colab,
set `FUSHA_PROJECT_DIR`. Steps 3–5 need no GPU and reuse the cached log-probs.

Checks without the dataset:
`python member_b/check_preprocess.py` and `python member_b/test_alignment.py`

### Where teammates continue

- **Member C:** train on `features_occurrences.parquet`, columns `feat_cols` from `config.py`, label `y_true`.
- **Member D:** use `preprocess.py` and the numbers in `preds_baseline.csv` / `metrics_baseline.json`.
- **Rerun with Member A's split:** copy `data/splits.csv` to `<FUSHA_PROJECT_DIR>/splits.csv` and rerun steps 1–5
  (step 2 still loads the model, but reuses the cached log-probs instead of running inference on every file).
- **Change targets or pairs:** edit `targets` / `pairs` in `config.py`, then rerun steps 2–5.

### Changes from the plan below

- Model: `Haopeng/iqra_CROTTC_conf_k3` (WavLM Large + Conformer K3, revision
  `d2a53bc2`), not `MostafaMaroof/wav2vec2-arabic-phoneme-asr`. Run in Colab, not the 3.12 venv.
- Targets: `H` (ح, competitor ه) and `E` (ع, competitor ء), not ح/هـ and ص/س. Confirm with the team.
- Split: a **provisional** seeded speaker split, because Member A's `data/splits.csv`
  was not on Drive at run time. Rerun with `data/splits.csv` before any held-out claim.
- Features are per phone occurrence (`features_occurrences.parquet`); column names are in `docs/features.md`.
- No trimming / length cap in `preprocess` (full utterance kept).

### Baseline results (818 annotated utterances, 0 inference errors)

| Split | Scope | n | macro-F1 | precision (err) | recall (err) |
|---|---|---|---|---|---|
| all | targets pooled | 1994 | 0.697 | 0.776 | 0.321 |
| test | targets pooled | 394 | 0.661 | 0.688 | 0.256 |
| test | H | 134 | 0.575 | 0.400 | 0.143 |
| test | E | 260 | 0.702 | 0.818 | 0.310 |

Speaker bootstrap 95% CI of macro-F1 (all): 0.664 – 0.734.
PER is about 1.5 on every split: the model outputs short vowels that the
annotations do not contain, so PER is not comparable with the published score.

### Not in the repo (licence CC BY-NC-ND 4.0)

`features.parquet`, `features_occurrences.parquet`, `preds_baseline*.csv`,
`per_by_utterance.csv`, `splits_provisional.csv` and the cached log-probs contain
or derive from the annotations. Share them privately with the team (Drive).

## Scope

- Pretrained model: `MostafaMaroof/wav2vec2-arabic-phoneme-asr` (frozen weights)
- One preprocessing function used by both evaluation and the demo
- Baseline decision: CTC decode, align, direct phone mismatch
- Feature table for the calibrated model

## Environment

PyTorch has no wheels for Python 3.14 yet, so use 3.12 for this folder:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-ml.txt
```

## Required files

| File | Contents |
|---|---|
| `preprocess.py` | `preprocess(path) -> np.ndarray` — 16 kHz mono, trimmed, length-capped, amplitude-normalised |
| `run_baseline.py` | inference over `data/splits.csv`, writes `runs/baseline/` |
| `extract_features.py` | writes `data/features.parquet` |
| `docs/features.md` | one line per feature: what it is and how it is computed |

## Feature table contract

One row per utterance. Required columns:

```
audio_path, speaker_id, split, label, contrast,
p_correct, p_competitor, margin, ratio,
max_confidence, entropy, mean_neighbour_confidence,
align_ok, n_del, n_ins, n_sub, target_frames, rel_position,
duration_sec, num_frames, energy
```

Rules:

- `p_correct` = posterior of the canonical phoneme at the target position
- `p_competitor` = posterior of the contrasting phoneme (ح vs هـ, ص vs س)
- nothing derived from `label` may enter the features (no leakage)
- one run for the whole dataset; the table is frozen once written

## Outputs

- `runs/baseline/metrics.json` — macro-F1, precision, recall, PER
- `runs/baseline/preds.csv` — `audio_path, p_mis, pred, abstain`
- `data/features.parquet`

## Watch out

- Same `audio_path` set as `data/splits.csv`, no re-filtering.
- Assert `samplerate == 16000` explicitly; mixed rates silently break features.
- Verify the model's label vocabulary actually contains ح / هـ / س / ص.
  If one is missing, report it immediately — it changes the project scope.
- Report inference time; Member D needs the number for the demo section.

## Review duty

You review Member D's demo (numbers must match `runs/*/preds.csv`).
