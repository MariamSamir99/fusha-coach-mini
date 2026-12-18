"""Member D - calibrate and measure the two live-recording guards in member_d/checks.py.

Uses train and validation clips only. The test split is never read.

  python -m member_d.calibrate_checks --part gate   # word check, from the cached logits (seconds)
  python -m member_d.calibrate_checks --part trim   # silence trim, re-runs the recogniser (minutes)

Gate: every clip is scored against its own word (should pass) and against each of the 16 app
words it is not (should be rejected). The threshold is chosen on train; val is reported.
Trim: each val clip with an H or S label is padded with room-like noise, as a laptop recording
would be, then scored with and without trim_speech(). Macro-F1 uses the frozen thresholds.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from member_b.alignment import decode
from member_b.extract_features import FEATURES, features_from_logits
from member_b.phonemes import canonical, normalize
from member_c.decision import decide
from member_d import checks
from member_d.pipeline import FushaCoach, load_prompts

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "_logits" / "9c2bc0bc8a8e" / "05bca981e72c_cpu_fp32_bs1"
OUT = ROOT / "member_d" / "checks_report.md"
CANDIDATES = [0.2, 0.25, 0.3, 0.34, 0.4, 0.5, 0.6, 0.67, 0.75, 0.8, 1.0]


def cache_path(p):
    digest = hashlib.sha256((AUDIO / p).read_bytes()).hexdigest()
    return CACHE / (hashlib.sha256((str(p) + "|" + digest).encode()).hexdigest() + ".npy")


def splits():
    df = pd.read_csv(ROOT / "data" / "splits.csv", keep_default_na=False,
                     dtype={"audio_path": str, "speaker_id": str})
    return df[df.split.isin(["train", "val"])].reset_index(drop=True)


def gate(coach):
    df = splits()
    app_words = sorted(set(load_prompts().arabic))
    id2tok = {v: k for k, v in coach.recognizer.vocab.items()}
    lex = checks.lexicon()                         # unique phone strings the app knows
    col = {k: i for i, k in enumerate(lex)}
    key = lambda w: " ".join(canonical(w))
    app_i = sorted({col[key(w)] for w in app_words})
    names, groups = checks.reduced_columns(coach.recognizer.vocab, coach.recognizer.blank)
    S, own_i, meta = [], [], []
    for k, r in enumerate(df.itertuples()):
        logits = np.load(cache_path(r.audio_path))
        hyp = " ".join(normalize(s[0]) for s in decode(logits, id2tok, coach.recognizer.blank))
        S.append(checks.word_scores(logits, [p.split() for p in lex], names, groups))
        own_i.append(col[key(r.text)])
        # "clear": the recogniser heard the right word's consonants exactly
        meta.append((r.split, int(r.label), checks.word_distance(key(r.text), hyp) == 0))
        if k % 1000 == 0:
            print(k, flush=True)
    S = np.asarray(S)
    split = np.array([m[0] for m in meta]); label = np.array([m[1] for m in meta])
    clear = np.array([m[2] for m in meta]); own_i = np.array(own_i)
    top = np.argsort(-S, axis=1)
    far = [set(col[k] for k in checks.competitors(lex[i], lex)) for i in range(len(lex))]

    def best_except(c, shown_i, extra=()):
        for j in top[c]:
            if j in far[shown_i] and j not in extra:
                return S[c, j]
        return -1e3

    own = S[np.arange(len(S)), own_i]
    comp_own = np.array([best_except(c, own_i[c]) for c in range(len(S))])
    pairs = [(c, a) for c in range(len(S)) for a in app_i if a != own_i[c]]
    pc = np.array([c for c, _ in pairs]); pa = np.array([a for _, a in pairs])
    shown = S[pc, pa]
    comp_known = np.array([best_except(c, a) for c, a in pairs])                  # what was said is in the list
    comp_unknown = np.array([best_except(c, a, {own_i[c]}) for c, a in pairs])    # what was said is not

    def ok(score, comp, floor, margin):
        return (score >= floor) & (comp - score <= margin)

    # Rule fixed before reading val. The app records one speaker close to a laptop mic, so the
    # reference is train clips of the right word, said correctly, that the recogniser hears
    # clearly. Floor: 2nd percentile of their right-word score. Margin: the smallest that still
    # lets at least 95% of them through. Noisier corpus clips pass less often; reported below.
    ref = (split == "train") & (label == 0) & clear
    floor = float(np.quantile(own[ref], 0.02))
    margin = next(m for m in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0]
                  if ok(own[ref], comp_own[ref], floor, m).mean() >= 0.95)
    g = ok(own, comp_own, floor, margin)
    nk = ok(shown, comp_known, floor, margin); nu = ok(shown, comp_unknown, floor, margin)
    table = []
    for sp in ["train", "val"]:
        m = split == sp; pm = split[pc] == sp; pcl = clear[pc]
        table.append({
            "split": sp,
            "right word said correctly passes": g[m & (label == 0)].mean(),
            "right word mispronounced passes": g[m & (label == 1)].mean(),
            "other word (in the app's list) rejected": 1 - nk[pm].mean(),
            "other word (not in the list) rejected": 1 - nu[pm].mean(),
            "clear clips: right word passes": g[m & clear].mean(),
            "clear clips: other word (in list) rejected": 1 - nk[pm & pcl].mean(),
            "clear clips: other word (not in list) rejected": 1 - nu[pm & pcl].mean(),
            "clips": int(m.sum()), "wrong-word pairs": int(pm.sum()), "clear clips": int((m & clear).sum()),
        })
    return pd.DataFrame(table), floor, margin


def noisy(audio, rng, snr_db, before, after):
    """Room-like noise around a clip: pink-ish noise at a fixed SNR to the speech."""
    n_b, n_a = int(before * 16000), int(after * 16000)
    white = rng.standard_normal(len(audio) + n_b + n_a)
    pink = np.convolve(white, np.ones(8) / 8, mode="same")
    speech_rms = float(np.sqrt(np.mean(np.square(audio))))
    pink *= speech_rms / (float(np.sqrt(np.mean(np.square(pink)))) * 10 ** (snr_db / 20))
    out = pink.astype(np.float32)
    out[n_b:n_b + len(audio)] += audio
    out /= max(float(np.max(np.abs(out))), 1e-8)
    return out


def macro_f1(y, pred):
    from sklearn.metrics import f1_score
    return f1_score(y, pred, average="macro", zero_division=0)


def trim(coach, limit=None):
    from member_b.preprocess import preprocess
    sp = pd.read_csv(ROOT / "data" / "splits.csv", keep_default_na=False,
                     dtype={"audio_path": str, "speaker_id": str})
    val = sp[(sp.split == "val") & (sp.contrast != "")].reset_index(drop=True)
    if limit:
        val = val.iloc[:limit]
    rng = np.random.default_rng(456)
    rec = coach.recognizer
    names, groups = checks.reduced_columns(rec.vocab, rec.blank)
    rows = []
    for k, r in enumerate(val.itertuples()):
        clean = preprocess(AUDIO / r.audio_path)
        before, after = rng.uniform(0.6, 1.4), rng.uniform(0.8, 1.6)
        snr = rng.uniform(20, 35)
        raw = noisy(clean, rng, snr, before, after)
        trimmed, did = checks.trim_speech(raw)
        conds = {"clean": clean, "noisy": raw, "noisy+trim": trimmed}
        same, _ = checks.trim_speech(clean)
        logits = {c: rec.infer([a])[0] for c, a in conds.items()}
        for c in [x for x in r.contrast.split("+") if x]:
            m = coach.models[c]
            for name, a in conds.items():
                f, base = features_from_logits(a, r.text, logits[name], rec.vocab, rec.blank, contrast=c)
                p = float(m["pipeline"].predict_proba(np.array([[f[x] for x in FEATURES]]))[0, 1])
                pred, abstain, _ = decide(p, m["threshold"], m["band"])
                rows.append({"contrast": c, "cond": name, "label": r.label, "pred": pred, "abstain": abstain,
                             "dur": len(a) / 16000, "gate": coach.check_word(logits[name], r.text)["passed"],
                             "clean_untouched": same is clean})
        if k % 25 == 0:
            print(f"{k}/{len(val)}", flush=True)
    d = pd.DataFrame(rows)
    out = []
    for name in ["clean", "noisy", "noisy+trim"]:
        x = d[d.cond == name]
        f1 = {c: macro_f1(x[x.contrast == c].label, x[x.contrast == c].pred) for c in ["H", "S"]}
        out.append({"condition": name, "H macro-F1": f1["H"], "S macro-F1": f1["S"],
                    "mean": (f1["H"] + f1["S"]) / 2, "median length s": x.dur.median(),
                    "word check passes": x.gate.mean()})
    untouched = d[d.cond == "clean"].clean_untouched.mean()
    return pd.DataFrame(out), untouched, len(val)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["gate", "trim"], required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    coach = FushaCoach()
    res = {}
    if args.part == "gate":
        table, floor, margin = gate(coach)
        res = {"table": table.to_dict("records"), "floor": floor, "margin": margin}
        print(table.T.to_string(float_format=lambda v: f"{v:.3f}"))
        print("floor", floor, "margin", margin)
    else:
        table, untouched, n = trim(coach, args.limit)
        res = {"table": table.to_dict("records"), "clean_untouched": untouched, "n_clips": n}
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print("clean clips left unchanged by trim:", untouched, "clips:", n)
    p = ROOT / "member_d" / f"checks_{args.part}.json"
    p.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
