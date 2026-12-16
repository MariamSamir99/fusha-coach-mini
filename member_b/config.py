# Member B settings shared by all steps (notebook sections 2 and the constants).
# Set FUSHA_PROJECT_DIR to run outside Colab.
import os
from pathlib import Path

# on Colab, mount Google Drive once
if os.path.exists('/content') and not os.path.exists('/content/drive/MyDrive'):
    from google.colab import drive
    drive.mount('/content/drive')

project_dir = Path(os.environ.get('FUSHA_PROJECT_DIR', '/content/drive/MyDrive/FushaCoach'))
out_dir = project_dir / 'member_b_crottc_k3'
logp_dir = out_dir / 'log_probs'
docs_dir = out_dir / 'docs'
plots_dir = out_dir / 'plots'
work_dir = out_dir / 'work'          # files passed from one step to the next
run_info_path = work_dir / 'run_info.json'

for p in [out_dir, logp_dir, docs_dir, plots_dir, work_dir]:
    p.mkdir(parents=True, exist_ok=True)

# final annotation -> model phone map, kept in the repo
member_b_dir = Path(__file__).resolve().parent
map_path = member_b_dir / 'phone_map' / 'annotation_to_model_map.csv'

ifmdd_dir = '/content/IF-MDD'
ifmdd_commit = None   # after the first run, paste the printed hash here to freeze the code

sr = 16000
eps = 1e-8
seed = 42

model_id = 'Haopeng/iqra_CROTTC_conf_k3'
model_revision = 'd2a53bc27774881dea55429332b422cbd6565c7c'
model_local_dir = '/content/iqra_CROTTC_conf_k3'

# Target phones are MODEL symbols.
# The proposal says H/h and S/s; the previous notebook used H and E. Confirm with the team.
targets = ['H', 'E']

# Confusable phone of each target (feature p_pair). These are assumptions, edit them.
pairs = {'H': 'h', 'E': '<'}

# Non-phone tokens. They are removed from the annotations and from the predictions.
drop_tokens = {'<blank>', '<unk>', '<bos>', '<eos>', 'sil', 'sp'}

# feature columns for Member C (no label-derived column may be here)
feat_cols = ['p_expected', 'p_expected_max', 'gop', 'p_competitor', 'margin', 'log_ratio', 'p_pair',
             'p_expected_win', 'p_other_win', 'blank_win', 'max_conf', 'entropy', 'neighbor_conf',
             'align_ok', 'span_frames', 'win_frames', 'near_ins', 'near_del', 'near_sub',
             'rel_pos', 'duration_sec', 'num_frames', 'noise_ratio', 'utt_align_ll']
