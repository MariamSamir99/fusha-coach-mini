# Quick self-check for preprocess.py with a fake audio file (no dataset needed).
# Run from the repo root:  python member_b/check_preprocess.py
import os
import sys
import tempfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import preprocess, SR

# make a 2-second stereo sine wave at 44.1 kHz with a DC offset
rate = 44100
t = np.arange(2 * rate) / rate
left = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.1
right = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.1
wave = np.stack([left, right], axis=1).astype(np.float32)

tmp_dir = tempfile.mkdtemp()
path = os.path.join(tmp_dir, "fake.wav")
sf.write(path, wave, rate)

w = preprocess(path)

# checks: mono, 16 kHz length, float32, zero mean, unit std
print("shape:", w.shape, "dtype:", w.dtype)
print("seconds:", round(len(w) / SR, 3))
print("mean:", round(float(w.mean()), 6), "std:", round(float(w.std()), 4))

assert w.ndim == 1
assert len(w) == 2 * SR
assert w.dtype == np.float32
assert abs(float(w.mean())) < 1e-3
assert abs(float(w.std()) - 1) < 1e-3

os.remove(path)
print("preprocess check passed")
