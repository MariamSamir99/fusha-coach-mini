# Step 1: dataset, annotations, audio path matching, speaker ids, split, tokenization.
# (notebook sections 3, 4, 5)  Output: work/ann.pkl and work/run_info.json
import json
import hashlib
import unicodedata
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

from config import project_dir, out_dir, work_dir, run_info_path, seed

# ---- 3. Dataset and annotations ----
dataset_dir = project_dir / 'L2-KSU-Dataset'

if not dataset_dir.exists():
    # needs a Hugging Face login: `huggingface-cli login` or HF_TOKEN in the environment
    dataset_dir = Path(snapshot_download(
        repo_id='IWAN/L2-KSU-Dataset',
        repo_type='dataset',
        token=True
    ))

print(dataset_dir)

zip_files = sorted(dataset_dir.rglob('*.zip'), key=lambda p: -p.stat().st_size)
print('zip files:', [(p.name, p.stat().st_size) for p in zip_files])

if len(zip_files) == 0:
    raise FileNotFoundError('L2-KSU zip archive was not found.')

audio_dir = Path('/content/L2-KSU')
audio_dir.mkdir(exist_ok=True)

if len(list(audio_dir.rglob('*.wav'))) == 0:
    with zipfile.ZipFile(zip_files[0]) as z:
        root = audio_dir.resolve()
        for m in z.infolist():
            dest = (audio_dir / m.filename).resolve()
            assert root in dest.parents or dest == root, f'unsafe path in zip: {m.filename}'
        z.extractall(audio_dir)

wav_files = list(audio_dir.rglob('*.wav'))
csv_files = list(dataset_dir.rglob('annotations.csv')) or list(audio_dir.rglob('annotations.csv'))

print('wav files:', len(wav_files))
print('annotation csv:', csv_files)
assert len(csv_files) > 0, 'annotations.csv was not found.'

ann = pd.read_csv(csv_files[0])
print(ann.shape)
print(ann.columns.tolist())

need = ['canon', 'ans', 'path']
assert all(c in ann.columns for c in need), f'missing columns: {[c for c in need if c not in ann.columns]}'

n0 = len(ann)
ann = ann.dropna(subset=need).copy()
print('rows dropped for missing values:', n0 - len(ann))

ann['path'] = ann['path'].astype(str).str.replace('\\', '/', regex=False).str.strip()
ann['utt_id'] = ann['path'].apply(lambda x: hashlib.sha1(x.encode()).hexdigest()[:12])
assert ann['utt_id'].is_unique, 'duplicate annotation paths'

print('annotated utterances:', len(ann))

# Match each annotation path to exactly one WAV. No guessing.
wav_by_name = {}
for f in wav_files:
    wav_by_name.setdefault(f.name, []).append(f.as_posix())

anchors = ['native_speakers', 'non-native_speakers', 'L2-KSU-Dataset']
tails, apaths, bad = [], [], []

for p in ann['path']:
    parts = p.split('/')
    k0 = min([parts.index(a) for a in anchors if a in parts], default=0)

    # longest path suffix first; the first suffix that matches any WAV decides
    for k in range(k0, len(parts)):
        tail = '/'.join(parts[k:])
        hits = [f for f in wav_by_name.get(parts[-1], []) if f.endswith('/' + tail) or f == tail]
        if hits:
            break

    if len(hits) == 1:
        apaths.append(hits[0])
    else:
        apaths.append('')
        bad.append((p, len(hits)))
    tails.append('/'.join(parts[k0:]))

ann['tail'] = tails
ann['audio_path'] = apaths

print('matched:', (ann['audio_path'] != '').sum(), '| not matched or ambiguous:', len(bad))
print(bad[:5])
assert len(bad) == 0, 'Fix the path matching before inference.'

# speaker id keeps the group and gender folders, so speaker1 of two groups are not merged.
ids, types = [], []

for t in ann['tail']:
    parts = t.split('/')
    i = [k for k, x in enumerate(parts) if x.lower().startswith('speaker')]
    ids.append('/'.join(parts[max(i[-1] - 2, 0): i[-1] + 1]) if i else '')
    types.append('non_native' if 'non-native_speakers' in parts else 'native' if 'native_speakers' in parts else 'unknown')

ann['speaker_id'] = ids
ann['speaker_type'] = types

assert (ann['speaker_id'] != '').all(), 'speaker folder not found in some paths'
bare = ann['speaker_id'].str.split('/').str[-1].nunique()

print('speakers:', ann['speaker_id'].nunique(), '| bare folder names:', bare)
print(ann['speaker_type'].value_counts())

# ---- 4. Speaker split ----
# Use Member A's splits.csv when it exists. Otherwise a provisional speaker split is made.
split_path = project_dir / 'splits.csv'

if split_path.exists():
    sp = pd.read_csv(split_path)
    sp.columns = [c.strip().lower() for c in sp.columns]
    key = [k for k in ['utt_id', 'path', 'speaker_id'] if k in sp.columns]
    assert 'split' in sp.columns and len(key) > 0, 'splits.csv needs split + utt_id / path / speaker_id'
    key = key[0]

    if key == 'path':
        sp['path'] = sp['path'].astype(str).str.replace('\\', '/', regex=False).str.strip()

    sp['split'] = sp['split'].astype(str).str.lower().replace({'validation': 'val', 'valid': 'val', 'dev': 'val'})
    assert set(sp['split']) <= {'train', 'val', 'test'}, set(sp['split'])

    sp = sp[[key, 'split']].drop_duplicates()
    assert sp[key].is_unique, 'splits.csv gives two splits to one key'

    n0 = len(ann)
    ann = ann.merge(sp, on=key, how='left')
    assert len(ann) == n0 and ann['split'].notna().all(), 'splits.csv does not cover every utterance'
    split_source = 'Member A splits.csv'

else:
    rng = np.random.default_rng(seed)
    spk_split = {}

    for t, g in ann.groupby('speaker_type'):
        s = np.array(sorted(g['speaker_id'].unique()))
        rng.shuffle(s)
        n_tr, n_va = int(round(0.6 * len(s))), int(round(0.2 * len(s)))

        for k, x in enumerate(s):
            spk_split[x] = 'train' if k < n_tr else 'val' if k < n_tr + n_va else 'test'

    ann['split'] = ann['speaker_id'].map(spk_split)
    ann[['utt_id', 'path', 'speaker_id', 'split']].to_csv(out_dir / 'splits_provisional.csv', index=False)
    split_source = 'PROVISIONAL speaker split (not Member A)'
    warnings.warn('Provisional split. Replace it with Member A splits.csv before final reporting.')

sets = {s: set(ann.loc[ann['split'] == s, 'speaker_id']) for s in ['train', 'val', 'test']}
assert not (sets['train'] & sets['val']) and not (sets['train'] & sets['test']) and not (sets['val'] & sets['test'])

print(split_source)
print(ann.groupby(['split', 'speaker_type']).agg(utterances=('utt_id', 'count'), speakers=('speaker_id', 'nunique')))

# ---- 5. Annotation tokenization ----
# One mode for the whole file (not per row).
has_space = ann['canon'].astype(str).str.contains(r'\s').mean()
token_mode = 'space' if has_space > 0.5 else 'char'
print('rows with spaces in canon:', round(has_space, 3), '-> token mode:', token_mode)

for col in ['canon', 'ans']:
    out = []
    for s in ann[col].astype(str):
        s = unicodedata.normalize('NFC', s.strip())

        if token_mode == 'space':
            toks = s.split()
        else:
            toks = []
            for ch in s:
                if ch.isspace():
                    continue
                if toks and (unicodedata.combining(ch) or unicodedata.category(ch) == 'Lm'):
                    toks[-1] += ch
                else:
                    toks.append(ch)

        out.append(toks)

    ann[col + '_tok'] = out

print('canon:', ann['canon_tok'].iloc[0])
print('ans:  ', ann['ans_tok'].iloc[0])

# ---- save for step 2 ----
ann.to_pickle(work_dir / 'ann.pkl')
run_info = {'split_source': split_source, 'token_mode': token_mode}
with open(run_info_path, 'w', encoding='utf-8') as fh:
    json.dump(run_info, fh, indent=2, ensure_ascii=False)

print('saved', work_dir / 'ann.pkl')
