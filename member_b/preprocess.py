import numpy as np
import soundfile as sf
from math import gcd
from scipy.signal import resample_poly

SR = 16000

def preprocess(path):
    w, sr0 = sf.read(path, dtype='float32', always_2d=True)   # (samples, channels)
    w = w.mean(axis=1)

    if sr0 != SR:
        g = gcd(int(sr0), SR)
        w = resample_poly(w, SR // g, int(sr0) // g).astype(np.float32)

    w = w - w.mean()
    w = w / (w.std() + 1e-7)

    assert len(w) > 0 and np.isfinite(w).all(), f'bad waveform: {path}'
    return w.astype(np.float32)
