# fusha-coach-mini

Phoneme-level mispronunciation detection for non-native learners of Modern Standard Arabic (MSA) — Speech Recognition course project.
> Note on granularity: the working corpus labels whole utterances, so detection is evaluated at
> **word** level with phoneme posteriors as model features. The audit behind that decision and the
> measured label noise are recorded in `docs/decisions.md` and `member_a/label_findings.md`.


The system takes a prompted MSA word/phrase plus a learner recording and classifies the
pronunciation of one target consonant as **acceptable** or **mispronounced**, with
conservative (abstaining) feedback. Two contrasts are targeted: /ħ/ vs /h/ (ح / هـ) and
/sˤ/ vs /s/ (ص / س).

---

## Run the demo

**Docker (recommended, CPU only, nothing else to install):**

```powershell
docker build -t fusha-coach-mini .
docker run --rm -p 7860:7860 fusha-coach-mini
```

Open http://localhost:7860, pick a word, tap the microphone button, say the word and tap again (or upload
an audio file); the result appears straight away. If the recording does not sound like the word on the
screen, the app says so instead of scoring it (`member_d/checks.py`). The build
downloads the pinned recogniser once (about 1.3 GB); the container then runs offline. No audio,
annotation or feature file of the corpus goes into the image.

**Without Docker (Python 3.12):**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-docker.txt
python app.py
```

**Reproduce every number** (needs the corpus in `data/raw`, see `member_b/prepare_local_data.py`):
`.\run_all.ps1` on Windows or `bash run_all.sh` elsewhere. It runs the tests, Member B's baseline and
features, Member C's training (skipped once the test set has been evaluated, see below), the
integration test and finally the app.

---

## Week-10 status (2026-12-18)

**Report:** [`docs/report/FushaCoach_Mini_Week10_Report.pdf`](docs/report/FushaCoach_Mini_Week10_Report.pdf) (markdown source: `docs/report/report.md`).

The integrated system runs on the word corpus and the frozen split (`docs/decisions.md`).

| Stage | Command | Output |
|---|---|---|
| B: recogniser, alignment, 16 features, baseline | `python -m member_b.run_baseline --batch-size 1 --device cpu` | `data/features_targets.parquet`, `runs/baseline/metrics.json` |
| C: classifier, curves, single test run | `python -m member_c.train_words [--final-test]` | `runs/final/` (models, `metrics_*.json`, `comparison.md`, `curves.png`) |
| D: demo pipeline and app | `python app.py` | http://localhost:7860 |
| D: demo equals evaluation | `python -m member_d.integration_test --all --latency 50` | `member_d/integration_report.md`, `member_d/latency.md` |

**Held-out test, word level** (292 recordings from 17 unseen speakers, 42 labelled mispronounced),
from `runs/final/comparison.md`:

| | Direct-decoding baseline | Calibrated classifier |
|---|---|---|
| Macro-F1 | 0.420 | 0.503 (+8.4 pp, 95% CI +2.4 to +13.6) |
| False rejection of correct words | 0.54 | 0.18 |
| Recall on mispronounced words | 0.57 | 0.19 |
| F1 on the error class | 0.24 | 0.17 |

The gain is real but one-sided: the classifier stops rejecting most correct learners, and in
exchange it catches fewer errors. Label noise caps what any model can reach on this corpus (Member A
estimates F1 near 0.75-0.80 at best). The demo returns exactly the decisions in
`runs/final/preds.csv` (323 of 323 held-out rows), in about 0.3 s per clip on a laptop CPU, and the
Docker container returns the same 323 decisions (`member_d/integration_report_docker.md`).

---

## Team ownership

| Member | Area | Folder | Main artefacts |
|---|---|---|---|
| **A** | Data audit, splits, phoneme map | `member_a/` | `data/splits.csv`, `member_a/data_audit_report.md` |
| **B** | Baseline ASR, alignment, features | `member_b/` | `data/features.parquet`, `runs/baseline/metrics.json` |
| **C** | Classifier, training curves, evaluation | `member_c/` | `runs/<exp>/`, `runs/final/metrics_test.json` |
| **D** | Web app, integration, docs | `member_d/` | `app.py`, `member_d/latency.md` |

Each member reviews one other member's component before the deadline.
Review rotation: A→C, B→D, C→A, D→B.

---

## Repository layout

```
.
├── member_a/            data audit, splits, QA gate
├── member_b/            baseline inference, alignment, feature extraction
├── member_c/            classifier training, curves, evaluation
├── member_d/            pipeline, integration and app checks, latency
├── app.py               the web app server (Member D)
├── web/                 the app's page, style and script
├── Dockerfile           CPU image of the demo; requirements-docker.txt pins every package
├── run_all.ps1 / .sh    reproduce everything from the frozen split
├── data/                raw audio + annotations (NOT committed) + frozen splits.csv
├── runs/                one folder per experiment: config, metrics, curves
├── docs/                reports, phoneme map, decisions log
├── requirements.txt     core (pandas, soundfile, sklearn, matplotlib)
├── requirements-ml.txt  Member B only (torch, transformers) - needs Python 3.12
└── requirements-demo.txt Member D only (web server)
```

---

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# verify the local environment with synthetic data (no download needed)
python member_a/00_smoke_test.py
```

In VS Code: `Ctrl+Shift+B` runs the default task (smoke test).
`F5` debugs the file currently open in the editor.

---

## Data rules

1. **Never commit** audio, `annotations.csv`, archives, or model weights.
   The corpus is gated and licensed CC BY-NC-ND 4.0.
2. `data/splits.csv` **is** committed — it is a frozen deliverable.
   It must not be edited. Any change requires a new `splits_v2.csv` and one line
   in `docs/decisions.md`.
3. Splits are **speaker-disjoint**. An utterance-level split invalidates every result.
4. The held-out **test set is touched once**, at the very end. No threshold tuning on test.

---

## Interface contract between members

Downstream code depends only on these files, never on each other's internals.

| File | Written by | Required columns |
|---|---|---|
| `data/splits.csv` | A | `audio_path, speaker_id, split, label [, text, contrast]` |
| `data/features.parquet` | B | `audio_path, speaker_id, split, label, contrast, <feature columns>` |
| `runs/<exp>/preds.csv` | C | `audio_path, p_mis, pred, abstain` |
| `runs/<exp>/metrics.json` | C | `macro_f1, precision, recall, per_contrast, threshold` |

`label` is always `1 = mispronounced`, `0 = correct`.

---

## Git workflow

```powershell
# one branch per member, one branch per task
git switch -c member-a/data-audit

git add <files>
git commit -m "A: add speaker-disjoint split script"
git push -u origin member-a/data-audit
```

Open a pull request into `main`. The reviewer assigned above approves it.
Keep `main` always runnable: `python member_a/00_smoke_test.py` must pass on `main`.

Commit message prefixes: `A:`, `B:`, `C:`, `D:`, `docs:`, `fix:`.

---

## Milestones

| Week | Deliverable | Owner |
|---|---|---|
| 7 | Data/licence audit, frozen split protocol, baseline scores | A, B |
| 10 | Working system + training curves + quantitative comparison | B, C, D |
| 13 | Final report, code, working demo | all |

Research vs engineering split: 70% rigorous evaluation and honest error analysis,
30% demo usability.
