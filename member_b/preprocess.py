"""Shared audio preprocessing for evaluation and the demo."""
from math import gcd
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16000
MAX_SECONDS = 6
MIN_SAMPLES = 400

def preprocess(path: str | Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if not len(x) or not np.isfinite(x).all() or sr <= 0:
        raise ValueError(f"Invalid or empty audio: {path}")
    x = x.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = gcd(sr, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, sr // g).astype(np.float32)
    peak = float(np.max(np.abs(x)))
    if peak <= 1e-8:
        raise ValueError(f"Silent audio: {path}")
    # Trim only exterior low-level silence, keep 40 ms of context.
    active = np.flatnonzero(np.abs(x) >= peak * 0.01)
    pad = int(0.04 * SAMPLE_RATE)
    x = x[max(0, int(active[0]) - pad):min(len(x), int(active[-1])+pad+1)]
    x = x[:MAX_SECONDS*SAMPLE_RATE]
    if len(x) < MIN_SAMPLES:
        x = np.pad(x, (0, MIN_SAMPLES-len(x)))
    x = x / max(float(np.max(np.abs(x))), 1e-8)
    return np.ascontiguousarray(x, dtype=np.float32)
