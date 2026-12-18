# Step 4: baseline evaluation (macro-F1, precision, recall, FRR/FAR, PER, speaker bootstrap CI).
# (notebook sections 17, 18)  No GPU needed.
# Input: features_occurrences.parquet, per_by_utterance.csv, preds_baseline_utterances.csv
# Output: metrics_baseline.json, preds_baseline.csv
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from config import out_dir, run_info_path, seed, model_id, model_revision, targets, pairs

occ = pd.read_parquet(out_dir / 'features_occurrences.parquet')
per_df = pd.read_csv(out_dir / 'per_by_utterance.csv')
pred_df = pd.read_csv(out_dir / 'preds_baseline_utterances.csv')
with open(run_info_path, encoding='utf-8') as fh:
    run_info = json.load(fh)
split_source = run_info['split_source']


# Baseline decision = the model phone aligned to the canonical phone differs from it (or is deleted).
# Macro-F1 is NaN when a class is absent (for example a native-only subset without errors).
def scores(d):
    y, p = d['y_true'].astype(int).to_numpy(), d['baseline_pred'].astype(int).to_numpy()
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    fn, tn = int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum())

    def f1(a, b, c):
        return 2 * a / (2 * a + b + c) if 2 * a + b + c else 0.0

    f1_err, f1_ok = f1(tp, fp, fn), f1(tn, fn, fp)
    both = (tp + fn > 0) and (tn + fp > 0)      # macro-F1 means nothing when a class is absent
    return {'n': len(d), 'n_err': tp + fn, 'macro_f1': (f1_err + f1_ok) / 2 if both else np.nan, 'f1_err': f1_err,
            'precision_err': tp / (tp + fp) if tp + fp else np.nan,
            'recall_err': tp / (tp + fn) if tp + fn else np.nan,
            'FRR': fp / (tn + fp) if tn + fp else np.nan,
            'FAR': fn / (fn + tp) if fn + tp else np.nan,
            'accuracy': (tp + tn) / len(d)}

# check against sklearn
d_ = occ[occ['is_target'] == 1]
assert d_['y_true'].nunique() == 2, 'the targets need both classes in the data'
assert abs(scores(d_)['macro_f1'] - f1_score(d_['y_true'], d_['baseline_pred'], labels=[0, 1], average='macro', zero_division=0)) < 1e-9

# `targets pooled` is the project metric; `all phones` is only a diagnostic
rows = []
for sp_ in ['all'] + sorted(occ['split'].unique()):
    d0 = occ if sp_ == 'all' else occ[occ['split'] == sp_]
    scopes = [('all phones', d0), ('targets pooled', d0[d0['is_target'] == 1])]
    scopes += [(t, d0[d0['phone'] == t]) for t in targets]
    scopes += [(f'targets pooled | {st}', d0[(d0['is_target'] == 1) & (d0['speaker_type'] == st)]) for st in ['native', 'non_native']]

    for name, d in scopes:
        if len(d):
            rows.append({'split': sp_, 'scope': name, **scores(d)})

tab = pd.DataFrame(rows)
print(tab.round(3).to_string())

# PER (pred vs ans) and the annotation gap (canon vs ans), by split
per_tab = per_df.groupby('split').agg(utterances=('utt_id', 'count'), ref_phones=('ref_len', 'sum'),
                                       edit_ans_pred=('edit_ans_pred', 'sum'), edit_canon_ans=('edit_canon_ans', 'sum'))
per_tab['PER'] = per_tab['edit_ans_pred'] / per_tab['ref_phones']
per_tab['canon_vs_ans'] = per_tab['edit_canon_ans'] / per_tab['ref_phones']
print(per_tab.round(4))

# speaker bootstrap CI of the macro-F1 on the pooled target phones
rg = np.random.default_rng(seed)
ci_rows = []

for sp_ in ['all'] + sorted(occ['split'].unique()):
    d = occ[occ['is_target'] == 1]
    d = d if sp_ == 'all' else d[d['split'] == sp_]
    spk = d['speaker_id'].unique()

    if len(spk) < 5:
        print(sp_, ': fewer than 5 speakers, no CI')
        continue

    g = {s: x for s, x in d.groupby('speaker_id')}
    v = [scores(pd.concat([g[s] for s in rg.choice(spk, len(spk))]))['macro_f1'] for _ in range(300)]
    ci_rows.append({'split': sp_, 'speakers': len(spk), 'macro_f1': scores(d)['macro_f1'],
                    'ci_low': np.nanpercentile(v, 2.5), 'ci_high': np.nanpercentile(v, 97.5)})

ci_tab = pd.DataFrame(ci_rows)
print(ci_tab.round(3))

# ---- 18. Export ----
preds = occ.merge(pred_df[['utt_id', 'canonical_sequence', 'actual_sequence', 'predicted_sequence']], on='utt_id', how='left')
preds.to_csv(out_dir / 'preds_baseline.csv', index=False)

counts = {'annotations': run_info['n_annotations'], 'inference_ok': run_info['n_inference_ok'],
          'inference_errors': run_info['n_inference_errors'],
          'phone_occurrences': len(occ), 'target_occurrences': int(occ['is_target'].sum())}

metrics_all = {
    'dataset': 'IWAN/L2-KSU-Dataset',
    'model_id': model_id,
    'model_revision': model_revision,
    'split_source': split_source,
    'evaluation_note': 'Cross-dataset evaluation (the model was published on Quranic data). '
                       + ('Held-out splits from Member A.' if split_source == 'Member A splits.csv' else 'Provisional split: no held-out claim.'),
    'baseline_definition': 'model phone aligned to the canonical phone differs from it or is deleted',
    'label_definition': 'phone aligned in ans differs from the canonical phone or is deleted',
    'targets': targets,
    'pairs': pairs,
    'counts': counts,
    'mdd_metrics': json.loads(tab.to_json(orient='records')),
    'per_by_split': json.loads(per_tab.reset_index().to_json(orient='records')),
    'macro_f1_speaker_bootstrap_ci': json.loads(ci_tab.to_json(orient='records'))
}

with open(out_dir / 'metrics_baseline.json', 'w', encoding='utf-8') as fh:
    json.dump(metrics_all, fh, indent=2, ensure_ascii=False)

print('saved to', out_dir)
