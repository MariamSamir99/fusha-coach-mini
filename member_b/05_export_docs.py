# Step 5: write docs/features.md and member_b_manifest.json, final checks, zip package.
# (notebook sections 18, 19)  No GPU needed.
import json
import zipfile
import datetime

import pandas as pd

from config import (project_dir, out_dir, logp_dir, docs_dir, work_dir, run_info_path,
                    model_id, model_revision, targets, pairs, drop_tokens, feat_cols)

ann = pd.read_pickle(work_dir / 'ann_mapped.pkl')
occ = pd.read_parquet(out_dir / 'features_occurrences.parquet')
features = pd.read_parquet(out_dir / 'features.parquet')
with open(run_info_path, encoding='utf-8') as fh:
    run_info = json.load(fh)
with open(out_dir / 'metrics_baseline.json', encoding='utf-8') as fh:
    metrics_all = json.load(fh)

split_source = run_info['split_source']
ifmdd_head = run_info['ifmdd_commit']

# ---- docs/features.md ----
defs = {
    'p_expected': 'Mean posterior of the canonical phone over the frames the forced alignment gives to it.',
    'p_expected_max': 'Maximum posterior of the canonical phone over the same frames.',
    'gop': 'Mean log posterior of the canonical phone over the same frames (GOP-style score).',
    'p_competitor': 'Highest mean posterior among the other phones (blank and drop tokens excluded) on the same frames.',
    'margin': 'p_expected - p_competitor.',
    'log_ratio': 'log((p_expected + eps) / (p_competitor + eps)).',
    'p_pair': 'Mean posterior of the confusable phone from `pairs` (NaN when the phone has no pair).',
    'p_expected_win': 'Max posterior of the canonical phone in the window between the previous and the next phone (includes blank frames; helps with spiky CTC).',
    'p_other_win': 'Max posterior of any other non-blank phone in the same window.',
    'blank_win': 'Mean blank posterior in the same window.',
    'max_conf': 'Max over the phone frames of the frame-wise maximum posterior.',
    'entropy': 'Mean frame entropy (all output classes) over the phone frames.',
    'neighbor_conf': 'Mean frame-wise maximum posterior on the frames of the previous and next canonical phones.',
    'align_ok': '1 if forced alignment gave frames to the phone, else 0 (all alignment features are NaN when 0).',
    'span_frames': 'Number of frames the forced alignment gives to the phone.',
    'win_frames': 'Number of frames in the window.',
    'near_ins': 'Insertions next to the phone in the canon-vs-pred alignment (the phone itself is not counted).',
    'near_del': 'Deletions of the previous or next canonical phone in the canon-vs-pred alignment.',
    'near_sub': 'Substitutions of the previous or next canonical phone in the canon-vs-pred alignment.',
    'rel_pos': 'Phone index / (number of canonical phones - 1).',
    'duration_sec': 'Duration of the preprocessed audio.',
    'num_frames': 'Number of CTC output frames.',
    'noise_ratio': '20th percentile / median of the frame RMS. A noise proxy, not a calibrated SNR.',
    'utt_align_ll': 'Forced-alignment log-likelihood of the canonical sequence divided by the number of frames.'
}
assert set(defs) == set(feat_cols), set(defs) ^ set(feat_cols)

table = '\n'.join(f'| `{k}` | {defs[k]} |' for k in feat_cols)

doc = f'''# Member B — features

## Setup
- Dataset: L2-KSU, annotated utterances only. Split: {split_source}.
- Model: `{model_id}` at revision `{model_revision}` (WavLM Large + 2-layer Conformer, kernel 3), frozen, greedy CTC.
- IF-MDD code commit: `{ifmdd_head}`.
- Audio: 16 kHz mono, zero mean / unit variance (`preprocess.py`). No trimming.
- Output: frame log-probabilities (71 classes, blank = 0). Class 70 has no label and stays `<unmapped:70>`.
- Target phones: {targets}. Confusable phones for `p_pair`: {pairs}.

## Labels
Canonical phones are aligned to the annotated `ans` phones (Levenshtein).
- `y_true = 0` if the aligned `ans` phone equals the canonical phone, `1` if it is a substitution or a deletion.
- `baseline_pred` is the same rule with the model prediction instead of `ans`.
The label comes from the human annotation only.

## Features (`feat_cols`)
| Feature | Definition |
|---|---|
{table}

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
'''

(docs_dir / 'features.md').write_text(doc, encoding='utf-8')

# ---- member_b_manifest.json ----
manifest = {
    'project': 'FushaCoach Mini', 'role': 'Member B',
    'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    'model_id': model_id, 'model_revision': model_revision,
    'yaml_sha1_original': run_info['yaml_sha1_original'],
    'yaml_sha1_patched': run_info['yaml_sha1_patched'],
    'ifmdd_commit': ifmdd_head,
    'versions': run_info['versions'],
    'device': run_info['device'], 'blank_id': run_info['blank_id'], 'sec_per_frame': run_info['sec_per_frame'],
    'targets': targets, 'pairs': pairs, 'drop_tokens': sorted(drop_tokens),
    'utt_id': 'sha1(path with / separators)[:12]',
    'split_source': split_source, 'token_mode': run_info['token_mode'],
    'counts': metrics_all['counts'],
    'forced_alignment_failures': run_info['forced_alignment_failures']
}
with open(out_dir / 'member_b_manifest.json', 'w', encoding='utf-8') as fh:
    json.dump(manifest, fh, indent=2, ensure_ascii=False)

print('saved docs and manifest')

# ---- 19. Final checks ----
need_files = ['preprocess.py', 'preds_baseline.csv', 'metrics_baseline.json', 'features.parquet',
              'features_occurrences.parquet', 'member_b_manifest.json']
for f in need_files:
    assert (out_dir / f).exists(), f
assert (docs_dir / 'features.md').exists()

assert features['utt_id'].is_unique
assert set(occ['utt_id']) <= set(features['utt_id'])
assert occ['y_true'].isin([0, 1]).all() and occ['baseline_pred'].isin([0, 1]).all()

for c in ['p_expected', 'p_expected_max', 'p_competitor', 'p_pair', 'p_expected_win', 'p_other_win', 'blank_win', 'max_conf']:
    v = occ[c].dropna()
    assert ((v >= 0) & (v <= 1 + 1e-6)).all(), c

# every utterance has one row per canonical phone
ann_i = ann.set_index('utt_id')
cnt = occ.groupby('utt_id').size()
assert (cnt == pd.Series({u: len(ann_i.at[u, 'canon_m']) for u in cnt.index})).all()

if split_source == 'Member A splits.csv':
    print('splits: Member A manifest')
else:
    print('WARNING: provisional split. Do not report these numbers as held-out results.')

print('alignment ok:', round(occ['align_ok'].mean(), 4), '| inference errors:', run_info['n_inference_errors'])
print('checks passed')

# ---- package (log_probs and work/ stay on Drive) ----
zip_logp = False   # set True to include log_probs (large, derived from licensed audio)
zip_path = project_dir / 'Member_B_WavLM_CROTTC_K3.zip'
zip_path.unlink(missing_ok=True)

with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(out_dir.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and (zip_logp or logp_dir not in p.parents) and work_dir not in p.parents:
            z.write(p, p.relative_to(out_dir))

print(zip_path)
for p in sorted(out_dir.rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts and logp_dir not in p.parents and work_dir not in p.parents:
        print(' -', p.relative_to(out_dir))
