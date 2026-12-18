"""Member D - two guards in front of the frozen classifier, for live recordings only.

The classifier answers one narrow question: inside the shown word, was the target letter
said as its competitor? It assumes the speaker said the shown word, in a short, tightly cut
clip like the corpus recordings (median 0.6 s). A browser recording breaks both assumptions:

1. trim_speech() cuts the silence and room noise around a take. Duration, frame count and
   energy are classifier features, so a 3 s take with 2.4 s of room noise is far outside
   the data the classifier was fitted on.
2. word_check() asks whether the shown word explains the recording well, and better than
   every other word the app knows (the 100-word corpus vocabulary). When it fails, the app
   answers "that was not the word" instead of judging one letter inside some other word.

Neither guard changes the classifier, its thresholds or the frozen test results. The gate
settings come from member_d/calibrate_checks.py, fitted on train clips only; validation
results are in member_d/checks_report.md. The test split is never read.
"""
import numpy as np

from member_b.alignment import align
from member_b.phonemes import VOWELS

SAMPLE_RATE = 16000

# The gate must not judge the contrast the classifier judges: ح said as هـ is still the
# shown word, said wrongly. Both letters of each pair count as the same consonant here.
FOLD = {"H": "h", "S": "s"}

# Set by member_d/calibrate_checks.py on train only; val reported in member_d/checks_report.md.
GATE_FLOOR = -3.37   # per-phone score below which the shown word does not explain the audio
GATE_MARGIN = 0.25   # another known word may explain the audio better by at most this much
# Competitors this close to the shown word (folded consonant distance) are not counted:
# حياة next to الحياة is not "another word" the check can or should tell apart.
NEAR = 0.34

FRAME = 400          # 25 ms
HOP = 160            # 10 ms
FLOOR_DB = -35.0     # never keep a frame this far below the loudest one
NOISE_FACTOR = 3.0   # a frame must be ~10 dB above the room-noise estimate
CEIL_DB = -20.0      # never drop a frame this close to the loudest one
MARGIN_SEC = 0.10    # context kept on each side of the speech


def consonants(phones):
    """Consonant tokens of a phone sequence, with the judged contrast folded away."""
    return [FOLD.get(t, t) for t in phones if t not in VOWELS and t != "<"]


def word_distance(canonical, decoded):
    """Consonant edits between the shown word and what the recogniser heard, divided by the
    number of consonants in the shown word. 0 = every consonant heard in order."""
    ref = consonants(str(canonical).split())
    hyp = consonants(str(decoded).split())
    if not ref:
        return 0.0
    return align(ref, hyp)[1] / len(ref)


NON_PHONE = {"[PAD]", "[UNK]", "|", "<s>", "</s>", "sil"}


def reduced_columns(vocab, blank):
    """Group the recogniser's tokens for the word check: one blank/silence column, one
    column per folded consonant, and a single column for every vowel."""
    from member_b.phonemes import normalize
    cols = {"_": [blank]}
    for tok, idx in vocab.items():
        if idx == blank:
            continue
        if tok in NON_PHONE:
            cols["_"].append(idx)
            continue
        g = normalize(tok)
        g = "V" if g in VOWELS else FOLD.get(g, g)
        cols.setdefault(g, []).append(idx)
    names = list(cols)
    return names, [cols[n] for n in names]


def word_scores(logits, words_phones, names, groups):
    """How well each candidate word explains the recording.

    CTC log-likelihood of the word (summed over all alignments, vowels and the judged
    contrast folded) minus the log-likelihood of the recogniser's own best path, divided by
    the number of phones in the word. 0 = the word explains the audio as well as anything
    could; more negative = the audio is something else. One value per entry of words_phones."""
    import torch
    x = torch.as_tensor(np.asarray(logits, dtype=np.float32))
    lp = torch.log_softmax(x, dim=-1)
    red = torch.stack([torch.logsumexp(lp[:, g], dim=-1) for g in groups], dim=-1)  # T x C
    T = red.shape[0]
    best = float(red.max(dim=-1).values.sum())
    col = {n: i for i, n in enumerate(names)}
    tgts = []
    for phones in words_phones:
        keys = ["V" if p in VOWELS else FOLD.get(p, p) for p in phones]
        tgts.append([col[k] for k in keys if k in col] or [col["V"]])
    n = len(tgts)
    nll = torch.nn.functional.ctc_loss(
        red.unsqueeze(1).expand(T, n, red.shape[1]), torch.tensor([i for t in tgts for i in t]),
        torch.full((n,), T, dtype=torch.long), torch.tensor([len(t) for t in tgts]),
        blank=0, reduction="none", zero_infinity=False)
    # a word too long for the recording gets an infinite loss: it cannot explain it
    return [max((-float(v) - best) / len(t), -1e3) if np.isfinite(float(v)) else -1e3
            for v, t in zip(nll, tgts)]


def lexicon():
    """Every distinct pronunciation the app knows: the 100-word corpus vocabulary, which
    contains the 16 practice words. Used as competitors for the word check."""
    from member_b.phonemes import LEXICON, canonical
    return sorted({" ".join(canonical(w)) for w in LEXICON})


def competitors(shown, keys):
    """The known pronunciations that count as a different word from `shown`."""
    return [k for k in keys if k != shown and word_distance(shown, k) > NEAR and word_distance(k, shown) > NEAR]


def word_check(scores, shown, floor=None, margin=None):
    """scores: {pronunciation: word_scores value} for the shown word and every competitor.

    Passes when the shown word explains the recording well enough on its own (floor) and no
    other known word explains it clearly better (margin). A random word usually fails one of
    the two."""
    floor = GATE_FLOOR if floor is None else floor
    margin = GATE_MARGIN if margin is None else margin
    own = scores[shown]
    others = {w: scores[w] for w in competitors(shown, scores)}
    closest = max(others, key=others.get)
    return {"score": own, "closest_other": closest, "closest_other_score": others[closest],
            "passed": bool(own >= floor and others[closest] - own <= margin)}


def trim_speech(audio, sr=SAMPLE_RATE):
    """Cut leading and trailing silence/room noise from a preprocessed clip.

    Returns (audio, trimmed). When nothing would be cut, the input array is returned
    unchanged, so a clip that is already tight (every corpus clip we checked) is scored
    exactly as in the evaluation."""
    if len(audio) < FRAME * 2:
        return audio, False
    n = 1 + (len(audio) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(np.square(audio[idx], dtype=np.float64), axis=1))
    peak = float(rms.max())
    if peak <= 0:
        return audio, False
    noise = float(np.percentile(rms, 10))
    thr = max(peak * 10 ** (FLOOR_DB / 20), NOISE_FACTOR * noise)
    thr = min(thr, peak * 10 ** (CEIL_DB / 20))
    active = np.flatnonzero(rms >= thr)
    margin = int(MARGIN_SEC * sr)
    start = max(0, int(active[0]) * HOP - margin)
    end = min(len(audio), int(active[-1]) * HOP + FRAME + margin)
    if start == 0 and end == len(audio):
        return audio, False
    out = audio[start:end]
    out = out / max(float(np.max(np.abs(out))), 1e-8)
    return np.ascontiguousarray(out, dtype=np.float32), True
