"""Member D - one inference pipeline for the demo, the integration test and the latency report.

Nothing here re-implements Member B or C: preprocessing, the recogniser and the features are
imported from member_b, the decision rule from member_c, the fitted models and thresholds are
read from runs/final/. The recogniser and the classifiers are loaded once, at construction.
"""
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import soundfile as sf

from member_b.extract_features import FEATURES, features_from_logits
from member_b.model import Recognizer
from member_b.preprocess import SAMPLE_RATE, preprocess
from member_c.decision import decide
from member_b.phonemes import canonical
from member_d import checks

ROOT = Path(__file__).resolve().parents[1]

CONTRAST_INFO = {
    "H": {"name": "ح vs هـ", "pair": "/ħ/ (ح) and /h/ (هـ)", "letters": ("ح", "هـ"), "ipa": ("/ħ/", "/h/")},
    "S": {"name": "ص vs س", "pair": "/sˤ/ (ص) and /s/ (س)", "letters": ("ص", "س"), "ipa": ("/sˤ/", "/s/")},
}


def load_prompts(path=ROOT / "docs" / "prompts.csv"):
    df = pd.read_csv(path, keep_default_na=False)
    need = {"prompt_id", "arabic", "contrast", "target_letter", "tip_en"}
    assert need <= set(df.columns), f"prompts.csv misses {need - set(df.columns)}"
    assert df["prompt_id"].is_unique
    return df


class FushaCoach:
    def __init__(self, runs_dir=None, prompts=None, device="cpu"):
        runs_dir = Path(runs_dir) if runs_dir else ROOT / "runs" / "final"
        cfg = json.loads((runs_dir / "config.json").read_text(encoding="utf-8"))
        self.config = cfg
        self.models = {}
        for c, info in cfg["contrasts"].items():
            bundle = joblib.load(runs_dir / info["model_file"])
            assert bundle["features"] == FEATURES, "feature order differs from Member B"
            assert bundle["contrast"] == c
            # the saved bundle and config.json must agree on the operating point
            assert abs(bundle["threshold"] - info["threshold"]) < 1e-12
            assert abs(bundle["band"] - info["abstention_band"]) < 1e-12
            self.models[c] = bundle
        self.prompts = load_prompts() if prompts is None else prompts
        t = time.perf_counter()
        self.recognizer = Recognizer(device)
        self._cols = checks.reduced_columns(self.recognizer.vocab, self.recognizer.blank)
        self._lexicon = checks.lexicon()
        self.load_seconds = time.perf_counter() - t

    # ------------------------------------------------------------------ audio input
    @staticmethod
    def readable_path(path):
        """Return a path soundfile can read. Browsers and phones may send formats libsndfile
        does not decode (webm, m4a); those are decoded once with ffmpeg to a WAV at the
        original channel layout. preprocess() still does all resampling and normalisation."""
        try:
            sf.info(str(path))
            return str(path), None
        except Exception:
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise ValueError("This audio format cannot be read. Please upload a WAV, FLAC, OGG or MP3 file.")
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp.close()
            try:
                subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(path), tmp.name], check=True)
            except BaseException:
                Path(tmp.name).unlink(missing_ok=True)  # a failed decode must not leave a copy behind
                raise
            return tmp.name, tmp.name

    def check_word(self, logits, text):
        """Did the recording sound like `text` rather than another word? See member_d/checks.py."""
        shown = " ".join(canonical(text))
        keys = list(dict.fromkeys([shown] + self._lexicon))
        sc = checks.word_scores(logits, [k.split() for k in keys], *self._cols)
        return checks.word_check(dict(zip(keys, sc)), shown)

    # ------------------------------------------------------------------ prediction
    def predict_word(self, path, text, contrast, guards=False):
        """Score one recording of `text` on one contrast. Returns a dict with timings."""
        if contrast not in self.models:
            raise ValueError(f"No model for contrast {contrast!r}")
        timings = {}
        src, tmp = self.readable_path(path)
        try:
            t0 = time.perf_counter()
            audio = preprocess(src)
            trimmed = False
            if guards:  # live recordings only; see member_d/checks.py
                audio, trimmed = checks.trim_speech(audio)
            t1 = time.perf_counter()
            logits = self.recognizer.infer([audio])[0]
            t2 = time.perf_counter()
            feats, base = features_from_logits(audio, text, logits, self.recognizer.vocab,
                                               self.recognizer.blank, contrast=contrast)
            t3 = time.perf_counter()
            m = self.models[contrast]
            x = np.array([[feats[k] for k in FEATURES]], dtype=float)
            p = float(m["pipeline"].predict_proba(x)[0, 1])
            pred, abstain, decision = decide(p, m["threshold"], m["band"])
            word = None
            if guards:
                word = self.check_word(logits, text)
                if not word["passed"]:
                    decision = "wrong_word"
            t4 = time.perf_counter()
        finally:
            if tmp:
                Path(tmp).unlink(missing_ok=True)
        timings = {"preprocess": t1 - t0, "inference": t2 - t1, "features": t3 - t2, "classify": t4 - t3,
                   "total": t4 - t0}
        frames = len(logits)
        sec_per_frame = len(audio) / SAMPLE_RATE / max(frames, 1)
        return {
            "text": text, "contrast": contrast,
            "p_mis": p, "pred": pred, "abstain": abstain, "decision": decision,
            "threshold": m["threshold"], "band": m["band"], "model": m["model"],
            "baseline_pred": int(base["pred"]),
            "target_token": base["target_token"], "canonical": base["canonical"], "decoded": base["decoded"],
            "target_start_sec": base["target_frame_start"] * sec_per_frame,
            "target_end_sec": base["target_frame_end"] * sec_per_frame,
            "features": {k: float(feats[k]) for k in FEATURES},
            "audio": audio, "duration_sec": len(audio) / SAMPLE_RATE,
            "timings": timings, "trimmed": trimmed, "word_check": word,
        }

    def predict(self, path, prompt_id, guards=False):
        row = self.prompts.loc[self.prompts["prompt_id"] == prompt_id]
        if row.empty:
            raise ValueError(f"Unknown prompt {prompt_id!r}")
        r = row.iloc[0]
        out = self.predict_word(path, r["arabic"], r["contrast"], guards=guards)
        out.update({"prompt_id": prompt_id, "target_letter": r["target_letter"], "tip_en": r["tip_en"]})
        return out
