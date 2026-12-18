# Step 3: alignments, PER, forced alignment, features per phone occurrence, plots.
# (notebook sections 14, 15, 16)  No GPU needed.
# Input: work/ann_mapped.pkl, work/res.pkl, log_probs/*.npz
# Output: features_occurrences.parquet, features.parquet, per_by_utterance.csv, plots/
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from config import out_dir, logp_dir, plots_dir, work_dir, run_info_path, eps, targets, pairs, drop_tokens, feat_cols
from alignment import edit_align, ctc_align

ann = pd.read_pickle(work_dir / 'ann_mapped.pkl')
res = pd.read_pickle(work_dir / 'res.pkl')
with open(run_info_path, encoding='utf-8') as fh:
    run_info = json.load(fh)

blank_id = run_info['blank_id']
id2token = {int(k): v for k, v in run_info['id2token'].items()}
token2id = {v: k for k, v in id2token.items()}

# load the cached log-probabilities from step 2
for u in res:
    res[u]['logp'] = np.load(logp_dir / f'{u}.npz')['log_probs']

ann_i = ann.set_index('utt_id')

# ---- 14. Alignments and PER ----
# edit_ans_pred / ref_len = PER; canon vs ans gives the label; canon vs pred gives the baseline decision.
al, per_rows = {}, []

for u, r in ann_i.iterrows():
    if u not in res:
        continue

    ref, ans, hyp = r['canon_m'], r['ans_m'], res[u]['pred']
    ans_map, _, d_ca = edit_align(ref, ans)
    pred_map, pred_ops, d_cp = edit_align(ref, hyp)
    _, _, d_ap = edit_align(ans, hyp)

    al[u] = {'ans_map': ans_map, 'pred_map': pred_map, 'pred_ops': pred_ops}
    per_rows.append({'utt_id': u, 'split': r['split'], 'speaker_type': r['speaker_type'], 'ref_len': len(ans),
                     'edit_ans_pred': d_ap, 'edit_canon_ans': d_ca, 'edit_canon_pred': d_cp,
                     'per': d_ap / max(len(ans), 1)})

per_df = pd.DataFrame(per_rows)
print('utterances aligned:', len(per_df), '| micro PER (pred vs ans):', round(per_df['edit_ans_pred'].sum() / per_df['ref_len'].sum(), 4))

# forced alignment of the canonical phones to the frames
paths, scores_ll, failed = {}, {}, []

for u, r in tqdm(ann_i.iterrows(), total=len(ann_i)):
    if u not in res:
        continue

    ids_ = [token2id[p] for p in r['canon_m']]
    path_, sc = ctc_align(res[u]['logp'], ids_, blank_id)
    paths[u] = path_
    scores_ll[u] = sc / res[u]['T'] if sc is not None else np.nan
    if path_ is None:
        failed.append((u, res[u]['T'], len(ids_)))

print('forced alignment ok:', len(paths) - len(failed), '/', len(paths))
print('failed (utt, frames, phones):', failed[:5])

# ---- 15. Features per phone occurrence ----
# The label and the baseline decision are never used to compute a feature.
other_ids = np.array([i for i, t in id2token.items() if i != blank_id and t not in drop_tokens])
rows = []

for u, r in tqdm(ann_i.iterrows(), total=len(ann_i)):
    if u not in res:
        continue

    ref, ans, hyp = r['canon_m'], r['ans_m'], res[u]['pred']
    a, lp, T = al[u], res[u]['logp'], res[u]['T']
    pr = np.exp(lp)
    fmax = pr.max(1)
    fent = -(pr * np.log(np.clip(pr, 1e-12, 1.0))).sum(1)
    path = paths[u]
    spf = res[u]['dur'] / T

    fr = [np.where(path == 2 * j + 1)[0] for j in range(len(ref))] if path is not None else [np.array([], dtype=int)] * len(ref)

    for j, p in enumerate(ref):
        k, q = a['ans_map'].get(j), a['pred_map'].get(j)
        act = ans[k] if k is not None else None
        prd = hyp[q] if q is not None else None

        row = {'utt_id': u, 'speaker_id': r['speaker_id'], 'speaker_type': r['speaker_type'], 'split': r['split'],
               'target_idx': j, 'phone': p, 'is_target': int(p in targets),
               'actual_phone': act, 'predicted_phone': prd, 'competitor': None,
               'y_true': int(act != p), 'baseline_pred': int(prd != p)}

        f = fr[j]
        row['align_ok'] = int(len(f) > 0)

        if len(f) > 0:
            pid = token2id[p]
            pm = pr[f].mean(0)
            oth = pm[other_ids].copy()
            oth[other_ids == pid] = 0
            c = int(other_ids[oth.argmax()])

            # window = frames between the previous and the next phone (includes blank frames)
            w0 = fr[j-1].max() + 1 if j > 0 and len(fr[j-1]) else 0
            w1 = fr[j+1].min() - 1 if j + 1 < len(ref) and len(fr[j+1]) else T - 1
            win = pr[min(w0, f.min()): max(w1, f.max()) + 1]

            nb = []
            if j > 0: nb += fr[j-1].tolist()
            if j + 1 < len(ref): nb += fr[j+1].tolist()

            row.update({
                'competitor': id2token[c],
                'p_expected': pm[pid],
                'p_expected_max': pr[f, pid].max(),
                'gop': lp[f, pid].mean(),
                'p_competitor': oth.max(),
                'margin': pm[pid] - oth.max(),
                'log_ratio': np.log((pm[pid] + eps) / (oth.max() + eps)),
                'p_pair': pm[token2id[pairs[p]]] if p in pairs else np.nan,
                'p_expected_win': win[:, pid].max(),
                'p_other_win': win[:, other_ids[other_ids != pid]].max(),
                'blank_win': win[:, blank_id].mean(),
                'max_conf': fmax[f].max(),
                'entropy': fent[f].mean(),
                'neighbor_conf': fmax[nb].mean() if nb else np.nan,
                'span_frames': len(f),
                'win_frames': len(win),
                'start_sec': f.min() * spf,
                'end_sec': (f.max() + 1) * spf
            })

        # near_* counts the neighbours only (the target's own sub/del is the baseline decision)
        near = {'ins': 0, 'del': 0, 'sub': 0}
        for op, i1, _ in a['pred_ops']:
            if op == 'ins' and i1 in (j, j + 1):
                near['ins'] += 1
            elif op in ('del', 'sub') and abs(i1 - j) == 1:
                near[op] += 1

        row.update({'near_ins': near['ins'], 'near_del': near['del'], 'near_sub': near['sub'],
                    'rel_pos': j / max(len(ref) - 1, 1), 'duration_sec': res[u]['dur'], 'num_frames': T,
                    'noise_ratio': res[u]['noise'], 'utt_align_ll': scores_ll[u]})
        rows.append(row)

occ = pd.DataFrame(rows)

assert not set(feat_cols) & {'y_true', 'baseline_pred', 'actual_phone', 'predicted_phone'}, 'leakage'
assert all(c in occ.columns for c in feat_cols)

print('occurrences:', len(occ), '| target occurrences:', int(occ['is_target'].sum()), '| alignment ok:', round(occ['align_ok'].mean(), 4))

t = occ[occ['is_target'] == 1]
print(t.groupby(['phone', 'y_true'])[['p_expected', 'p_expected_win', 'gop', 'margin', 'log_ratio']].mean())
print(t[feat_cols].describe().T[['count', 'mean', 'min', 'max']])

# One row per annotated utterance, target phones only. Member C should prefer features_occurrences.parquet
# (one row per phone): here the features are averaged and the label is 'any error' for the target in the utterance.
features = ann[['utt_id', 'speaker_id', 'speaker_type', 'split']].copy()
features = features[features['utt_id'].isin(res)]

for t in targets:
    g = occ[occ['phone'] == t].groupby('utt_id')
    part = g[feat_cols].mean().add_prefix(f'{t}__')
    part[f'{t}__n'] = g.size()
    part[f'label__{t}'] = g['y_true'].max()
    part[f'baseline__{t}'] = g['baseline_pred'].max()
    features = features.merge(part, left_on='utt_id', right_index=True, how='left')
    features[f'{t}__n'] = features[f'{t}__n'].fillna(0).astype(int)

print(features.shape)

# ---- 16. Plots (visual check) ----
t = occ[occ['is_target'] == 1].dropna(subset=['p_expected'])

fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
for y in (0, 1):
    ax[0].hist(t.loc[t['y_true'] == y, 'p_expected'], bins=20, alpha=0.6, label=f'y_true={y}')
    ax[1].hist(t.loc[t['y_true'] == y, 'gop'].clip(lower=-15), bins=20, alpha=0.6, label=f'y_true={y}')
ax[0].set(title='p_expected on target phones', xlabel='posterior')
ax[1].set(title='gop on target phones', xlabel='mean log posterior')
ax[0].legend()
fig.savefig(plots_dir / 'target_feature_hist.png', dpi=120, bbox_inches='tight')
plt.close(fig)

# forced alignment of one utterance: heat map = posterior of each canonical phone, red dots = frames given to it
err = occ[(occ['is_target'] == 1) & (occ['y_true'] == 1) & (occ['align_ok'] == 1)]
u = err['utt_id'].iloc[0] if len(err) else next(iter(paths))
ref = ann_i.loc[u, 'canon_m']
pr = np.exp(res[u]['logp'])

fig, ax = plt.subplots(figsize=(12, 4))
ax.imshow(np.stack([pr[:, token2id[p]] for p in ref]), aspect='auto', origin='lower')
for j in range(len(ref)):
    f = np.where(paths[u] == 2 * j + 1)[0] if paths[u] is not None else []
    ax.plot(f, [j] * len(f), 'r.', ms=3)
ax.set_yticks(range(len(ref)))
ax.set_yticklabels(ref, fontsize=6)
ax.set(xlabel='frame', title=f'forced alignment, utterance {u}')
fig.savefig(plots_dir / 'forced_alignment_example.png', dpi=120, bbox_inches='tight')
plt.close(fig)

# ---- save for steps 4 and 5 (and Member C) ----
occ.to_parquet(out_dir / 'features_occurrences.parquet', index=False)
features.to_parquet(out_dir / 'features.parquet', index=False)
per_df.to_csv(out_dir / 'per_by_utterance.csv', index=False)

run_info['phone_occurrences'] = len(occ)
run_info['target_occurrences'] = int(occ['is_target'].sum())
run_info['forced_alignment_failures'] = len(failed)
with open(run_info_path, 'w', encoding='utf-8') as fh:
    json.dump(run_info, fh, indent=2, ensure_ascii=False)

print('saved features to', out_dir)
