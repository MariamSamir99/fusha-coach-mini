# Member B — baseline ASR, alignment, feature extraction

Pinned frozen model + one shared preprocessing/extraction pipeline.
See [feature definitions and protocol](../docs/features.md).

## Run from repo root (Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
# Install a torch wheel suitable for your CPU/CUDA system first.
pip install -r requirements.txt -r member_b/requirements.txt
python -m pytest member_b/tests -q
python -m member_b.prepare_local_data
python -m member_b.run_baseline --batch-size 4 --device auto
```

For Linux/Colab use python3 and source .venv/bin/activate if needed.
A GPU is strongly recommended. The model is approximately 1.2 GB.
Set --device cpu if no CUDA is available. Use --batch-size 1 on a
small GPU or if out-of-memory occurs.

Smoke on real data, without overwriting final outputs:

```bash
python -m member_b.run_baseline --limit 16 --batch-size 4 --out data/smoke_features.parquet --runs data/_smoke_runs
```

### Outputs (local only until corpus permissions confirmed)

- data/features.parquet — one row per frozen utterance, 16 features plus metadata.
- runs/baseline/preds.csv — fixed predictions plus alignment diagnostics.
- runs/baseline/metrics.json — train/val baseline metrics, canonical PER, timing.
- data/_logits/ — resumable private cache.
- docs/features.md — methodology, limitations and feature definitions.

The held-out test predictions are computed once with the frozen rule, but
test metrics are deliberately deferred. Member C may call metrics() on
the test predictions after freezing all model/threshold choices.
Do not use --final-test before that point. H+S retains one row; H/S
evaluation includes H+S in both contrast groups. The labels are word-level.
No-target rows are retained with a documented consonant fallback.

## Reuse in Member D

```python
from member_b.model import Recognizer
from member_b.preprocess import preprocess
from member_b.extract_features import FEATURES, features_from_logits

recognizer = Recognizer()  # one instance per process
def predict_features(path, prompt):
    audio = preprocess(path)
    logits = recognizer.infer([audio])[0]
    features, baseline = features_from_logits(audio, prompt, logits,
                                             recognizer.vocab, recognizer.blank)
    return features, baseline
```

Use the exact FEATURES order expected by C's fitted pipeline. Use the
same selected word/contrast aggregation for evaluation and the demo;
do not assert phoneme-level diagnostic accuracy from word-level labels.
B reviews D's demo once it is implemented.

## Verification

Run tests with pytest. A synthetic end-to-end artifact test verifies
column order, split preservation, prediction alignment and deferred test
metrics. This is distinct from a real pretrained-model inference test.
