# Step 2: load the model, apply the phone map, preprocess audio, run inference (greedy CTC).
# (notebook sections 1, 6, 9, 11, 12, 13)  Needs a GPU runtime (Colab).
# Input: work/ann.pkl   Output: log_probs/*.npz, work/ann_mapped.pkl, work/res.pkl,
#        preds_baseline_utterances.csv, preprocess.py copy, run_info.json updated
import os
import sys
import re
import json
import shutil
import hashlib
import platform
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from huggingface_hub import snapshot_download

from config import (out_dir, logp_dir, plots_dir, work_dir, run_info_path, map_path, member_b_dir,
                    ifmdd_dir, ifmdd_commit, sr, eps, model_id, model_revision, model_local_dir,
                    targets, pairs, drop_tokens)
from alignment import edit_align
from preprocess import preprocess

# ---- 1. IF-MDD code (model classes) ----
if not os.path.exists(ifmdd_dir):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/Secondtonumb/IF-MDD.git', ifmdd_dir], check=True)
if ifmdd_commit:
    subprocess.run(['git', '-C', ifmdd_dir, 'checkout', '-q', ifmdd_commit], check=True)

ifmdd_head = subprocess.check_output(['git', '-C', ifmdd_dir, 'rev-parse', 'HEAD']).decode().strip()
print('IF-MDD commit:', ifmdd_head)

sys.path.insert(0, ifmdd_dir)

import torchaudio
if not hasattr(torchaudio, 'list_audio_backends'):   # torchaudio >= 2.9 removed it; speechbrain 1.0.3 still calls it at import
    torchaudio.list_audio_backends = lambda: ['soundfile']

from speechbrain.inference.ASR import EncoderASR
import speechbrain, transformers

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('torch:', torch.__version__)
print('speechbrain:', speechbrain.__version__)
print('transformers:', transformers.__version__)
print('device:', device)

ann = pd.read_pickle(work_dir / 'ann.pkl')
with open(run_info_path, encoding='utf-8') as fh:
    run_info = json.load(fh)

# ---- 6. Download the model (revision pinned) and patch the yaml ----
model_dir = Path(snapshot_download(
    repo_id=model_id,
    revision=model_revision,
    local_dir=model_local_dir
))

print(sorted(x.name for x in model_dir.iterdir()))
for f in ['inference.yaml', 'model.ckpt', 'perceived_ssl.ckpt', 'tokenizer.ckpt']:
    assert (model_dir / f).exists(), f'missing {f}'

yaml_raw = (model_dir / 'inference.yaml').read_text(encoding='utf-8')
yaml_text = yaml_raw

edits = {
    'lab_enc_file': f'"{model_dir}/tokenizer.ckpt"',
    'save_folder': f'"{model_dir}"',
    'output_folder': '"/content/crottc_output"',
    'data_folder_save': f'"{model_dir}"'
}

for key, val in edits.items():
    yaml_text, n = re.subn(rf'(?m)^{key}:.*$', lambda m: f'{key}: {val}', yaml_text)
    assert n == 1, f'{key}: expected 1 match, got {n}'

# Do not download the original WavLM weights. perceived_ssl.ckpt has the fine-tuned ones.
yaml_text, n = re.subn(
    r'(?m)^([ \t]*)output_all_hiddens:[ \t]*False[ \t]*$',
    lambda m: m.group(0) + '\n' + m.group(1) + 'load_pretrained_weights: False',
    yaml_text,
    count=1
)
assert n == 1, 'output_all_hiddens line not found'

cfg_path = Path('/content/crottc_inference.yaml')
cfg_path.write_text(yaml_text, encoding='utf-8')

print('kernel_size 3:', 'kernel_size: 3' in yaml_text)
print('machine paths left in the yaml:')
for line in yaml_text.splitlines():
    if '/home/' in line and not line.lstrip().startswith('#'):
        print('  ', line.strip())

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

asr = EncoderASR.from_hparams(
    source=str(model_dir),
    hparams_file=str(cfg_path),
    savedir='/content/crottc_work',
    run_opts={'device': device}
)
asr.mods.eval()

blank_id = asr.tokenizer.get_blank_index()
id2token = {int(k): v for k, v in asr.tokenizer.ind2lab.items()}
token2id = {v: k for k, v in id2token.items()}

print('blank id:', blank_id)
print('tokenizer size:', len(token2id))
print('encoder:', type(asr.mods.encoder).__name__)

assert blank_id == 0
assert len(token2id) == 70

for t in targets:
    assert t in token2id, f'target {t} is not in the vocabulary'
for t, c in pairs.items():
    assert t in token2id and c in token2id, f'pair {t},{c} is not in the vocabulary'

print('drop tokens found in vocabulary:', sorted(drop_tokens & set(token2id)))
print('output class 70 has no label: it is kept as <unmapped:70> if predicted.')

# ---- 9. Annotation -> model phone map (this step decides every label) ----
syms = sorted(set(x for r in ann['canon_tok'] for x in r) | set(x for r in ann['ans_tok'] for x in r))
print('annotation symbols:', len(syms))

default_map = {
    'ب': 'b', 'ت': 't', 'ث': '^', 'ج': 'j', 'ح': 'H', 'خ': 'x', 'د': 'd', 'ر': 'r', 'ز': 'z', 'ذ': '*',
    'س': 's', 'ش': '$', 'ص': 'S', 'ض': 'D', 'ط': 'T', 'ظ': 'Z', 'ع': 'E', 'غ': 'g', 'ف': 'f',
    'ق': 'q', 'ك': 'k', 'ل': 'l', 'م': 'm', 'ن': 'n', 'ه': 'h', 'ء': '<', 'أ': '<', 'إ': '<', 'SIL': 'DROP',
    'ħ': 'H', 'sˤ': 'S', 'ʕ': 'E'
}

if not map_path.exists():
    guess = [default_map.get(s, s) for s in syms]
    pd.DataFrame({
        'annotation_symbol': syms,
        'model_token': [g if g == 'DROP' or all(p in token2id for p in g.split()) else '' for g in guess]
    }).to_csv(map_path, index=False)
    print('created', map_path, '-> REVIEW IT')

map_df = pd.read_csv(map_path, keep_default_na=False, dtype=str)
mp = dict(zip(map_df['annotation_symbol'], map_df['model_token'].str.split().str.join(' ')))   # a value can hold several phones

many = map_df[map_df['model_token'] != ''].groupby('model_token')['annotation_symbol'].apply(list)
print('many-to-one:', many[many.str.len() > 1].to_dict())
print('annotation symbols mapped to the targets:', {t: [s for s, v in mp.items() if t in v.split()] for t in targets})
print('multi-phone rows:', {s: v for s, v in mp.items() if len(v.split()) > 1})

unmapped = [s for s in syms if mp.get(s, '') == '']
bad = [(s, mp[s]) for s in syms if mp.get(s, '') not in ('', 'DROP') and not all(p in token2id for p in mp[s].split())]
print('unmapped:', unmapped)
print('not in model vocabulary:', bad)
assert not unmapped and not bad, f'Fix {map_path} (DROP removes a symbol), then rerun this step.'

for c in ['canon', 'ans']:
    ann[c + '_m'] = [
        [p for x in r if mp[x] != 'DROP' for p in mp[x].split() if p not in drop_tokens]   # one symbol can give several phones
        for r in ann[c + '_tok']
    ]

assert ann['canon_m'].str.len().min() > 0 and ann['ans_m'].str.len().min() > 0, 'empty sequence after mapping'
print('canon/ans with equal length:', round((ann['canon_m'].str.len() == ann['ans_m'].str.len()).mean(), 3))

# ---- 11. Target-phone labels from the annotations only (no model yet) ----
rows = []
for _, r in ann.iterrows():
    mp_, _, _ = edit_align(r['canon_m'], r['ans_m'])
    for j, p in enumerate(r['canon_m']):
        if p in targets:
            k = mp_[j]
            rows.append({'split': r['split'], 'speaker_type': r['speaker_type'], 'phone': p,
                         'y': int(k is None or r['ans_m'][k] != p)})

aud = pd.DataFrame(rows)
assert len(aud) > 0, 'no target phone in the canonical sequences'
print(aud.groupby(['phone', 'split', 'y']).size().unstack(fill_value=0))
print(aud.groupby(['phone', 'speaker_type', 'y']).size().unstack(fill_value=0))

cnt = aud.groupby(['phone', 'split'])['y'].agg(['sum', 'count'])
print('target phone / split with fewer than 10 mispronounced examples (metrics there are weak):')
print(cnt[cnt['sum'] < 10])

# ---- 12. Preprocessing (same preprocess.py as Member D's demo) ----
shutil.copy(member_b_dir / 'preprocess.py', out_dir / 'preprocess.py')

infos = [sf.info(p) for p in ann['audio_path']]
au = pd.DataFrame({'sr': [i.samplerate for i in infos], 'ch': [i.channels for i in infos], 'dur': [i.duration for i in infos]})

print(au['sr'].value_counts())
print(au['ch'].value_counts())
print(au['dur'].describe())
print('shorter than 0.3 s:', int((au['dur'] < 0.3).sum()), '| longer than 30 s:', int((au['dur'] > 30).sum()))

w = preprocess(ann.iloc[0]['audio_path'])
print('shape:', w.shape, '| dtype:', w.dtype, '| seconds:', round(len(w) / sr, 2), '| mean/std:', round(float(w.mean()), 4), round(float(w.std()), 3))
assert w.ndim == 1 and abs(w.mean()) < 1e-3 and abs(w.std() - 1) < 1e-2

fig, ax = plt.subplots(figsize=(12, 2.5))
ax.plot(np.arange(len(w)) / sr, w, lw=0.5)
ax.set(xlabel='Time (sec)', title='Preprocessed audio')
fig.savefig(plots_dir / 'preprocessed_audio.png', dpi=120, bbox_inches='tight')
plt.close(fig)

with torch.no_grad():
    lp = asr.encode_batch(torch.from_numpy(w).unsqueeze(0).to(device), torch.tensor([1.0], device=device))
lp = lp[0].float().cpu().numpy()

print('output:', lp.shape, '| frames per second:', round(len(lp) / (len(w) / sr), 1))
assert lp.shape[1] == 71
assert np.allclose(np.exp(lp).sum(1), 1, atol=1e-3), 'output is not log-probabilities'

# ---- 13. Inference (resumable: log-probs cached in log_probs/) ----
res, errs = {}, []

for _, r in tqdm(ann.iterrows(), total=len(ann)):
    u = r['utt_id']
    f = logp_dir / f'{u}.npz'

    try:
        w = preprocess(r['audio_path'])

        if f.exists():
            lp = np.load(f)['log_probs']
        else:
            with torch.no_grad():
                lp = asr.encode_batch(torch.from_numpy(w).unsqueeze(0).to(device), torch.tensor([1.0], device=device))
            lp = lp[0].float().cpu().numpy()
            assert lp.shape[1] == 71 and np.isfinite(lp).all()
            np.savez_compressed(f, log_probs=lp)

        # greedy CTC: collapse repeats, remove blank and drop tokens
        pred, last = [], -1
        for k in lp.argmax(1):
            if k != last and k != blank_id:
                tok = id2token.get(int(k), f'<unmapped:{int(k)}>')
                if tok not in drop_tokens:
                    pred.append(tok)
            last = k

        # noise proxy: 20th percentile / median of the frame RMS (not a calibrated SNR)
        c = np.cumsum(np.r_[0.0, w.astype(np.float64) ** 2])
        e = np.sqrt((c[400:] - c[:-400]) / 400)[::160] if len(w) > 400 else np.array([np.nan])
        noise = float(np.nanpercentile(e, 20) / (np.nanmedian(e) + eps))

        # log-probs stay in log_probs/*.npz; later steps load them from there
        res[u] = {'pred': pred, 'dur': len(w) / sr, 'T': len(lp), 'noise': noise}

    except Exception as ex:
        errs.append({'utt_id': u, 'audio_path': r['audio_path'], 'error': repr(ex)})

print('successful:', len(res), '| errors:', len(errs))
if errs:
    pd.DataFrame(errs).to_csv(out_dir / 'inference_errors.csv', index=False)
    print(pd.DataFrame(errs).head())
assert len(res) > 0

ann_i = ann.set_index('utt_id')

pred_df = pd.DataFrame([{
    'utt_id': u, 'split': r['split'], 'speaker_id': r['speaker_id'],
    'canonical_sequence': ' '.join(r['canon_m']),
    'actual_sequence': ' '.join(r['ans_m']),
    'predicted_sequence': ' '.join(res[u]['pred']),
    'duration_sec': res[u]['dur'], 'num_frames': res[u]['T']
} for u, r in ann_i.iterrows() if u in res])

sec_per_frame = float(np.median([v['dur'] / v['T'] for v in res.values()]))
print('seconds per frame (median):', round(sec_per_frame, 4))

seen = set(x for r in ann['canon_m'] for x in r) | set(x for r in ann['ans_m'] for x in r)
extra = Counter(t for v in res.values() for t in v['pred'] if t not in seen)
print('predicted tokens that never appear in the annotations:', extra.most_common(10))
print(pred_df.head(8))

# ---- save for step 3 ----
ann.to_pickle(work_dir / 'ann_mapped.pkl')
pd.to_pickle(res, work_dir / 'res.pkl')
pred_df.to_csv(out_dir / 'preds_baseline_utterances.csv', index=False)

run_info.update({
    'ifmdd_commit': ifmdd_head,
    'yaml_sha1_original': hashlib.sha1(yaml_raw.encode()).hexdigest(),
    'yaml_sha1_patched': hashlib.sha1(yaml_text.encode()).hexdigest(),
    'versions': {'python': platform.python_version(), 'torch': torch.__version__,
                 'speechbrain': speechbrain.__version__, 'transformers': transformers.__version__},
    'device': device, 'blank_id': int(blank_id), 'sec_per_frame': sec_per_frame,
    'id2token': {str(k): v for k, v in id2token.items()},
    'n_annotations': len(ann), 'n_inference_ok': len(res), 'n_inference_errors': len(errs)
})
with open(run_info_path, 'w', encoding='utf-8') as fh:
    json.dump(run_info, fh, indent=2, ensure_ascii=False)

print('saved', work_dir)
