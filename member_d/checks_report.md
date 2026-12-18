# Live-recording guards - calibration and validation (Member D)

Code: `member_d/checks.py`. Numbers: `python -m member_d.calibrate_checks --part gate` and
`--part trim` (raw values in `checks_gate.json` and `checks_trim.json`). Train and validation clips
only; the test split is never read. The classifier, its thresholds and the frozen test results are
unchanged: the guards only decide whether a live recording is scored, and in what shape it reaches
the classifier.

## Why

A live test on a laptop (2026-12-18) showed two problems:

1. **Other words were scored as correct.** The classifier answers one question: inside the shown
   word, was the target letter said as its competitor? It never checks that the shown word was said.
2. **Microphone takes do not look like the training clips.** Corpus clips are cut tightly (median
   0.63 s). A browser take is 2 to 4 s with room noise around the word, and the existing trim (1% of
   the peak) keeps that noise. Duration, frame count and energy are classifier features.

## 1. Silence trim

`trim_speech()` keeps the frames above both 35 dB below the loudest frame and about 10 dB above the
room-noise estimate (10th percentile of frame energy), plus 100 ms on each side. It never drops a frame
within 20 dB of the loudest one.

Experiment: each of the 330 validation clips with an H or S label (360 rows) is padded with 0.6 to 1.4 s
of noise before and 0.8 to 1.6 s after, at 20 to 35 dB SNR, as a laptop take would be. Macro-F1 uses
the frozen thresholds (seed 456).

| Condition | H macro-F1 | S macro-F1 | Mean | Median length |
|---|---|---|---|---|
| Clip as recorded in the corpus | 0.753 | 0.597 | 0.675 | 0.63 s |
| Padded like a microphone take | 0.159 | 0.340 | 0.249 | 2.87 s |
| Padded, then trimmed | 0.762 | 0.486 | 0.624 | 0.82 s |

Without the trim, a microphone take collapses the classifier (H falls to 0.16). The trim recovers most
of it. 84% of these validation clips, as recorded in the corpus, are left exactly as they were; the rest
lose some edge noise.

## 2. Word check

`word_check()` scores how well each known word explains the recording: the CTC log-likelihood of the
word (all alignments; vowels merged; H/h and S/s merged, so the contrast being judged never counts
against the word) minus the recogniser's own best path, per phone. The app scores the recording only if

- the shown word scores at least **-3.37** (floor), and
- no other known word scores more than **0.25** above it (margin).

Known words: the 100-word corpus vocabulary (`member_b/phonemes.py`). Words within one consonant of the
shown word (for example حياة next to الحياة) are not counted as competitors.

Rule, fixed before reading validation: the app records one speaker close to a laptop microphone, so the
reference is train clips of the right word, said correctly, that the recogniser hears clearly (its
greedy output has exactly the word's consonants). Floor = their 2nd percentile; margin = the
smallest value that still lets at least 95% of them through.

| Validation (984 clips, 14,600 wrong-word pairs) | Rate |
|---|---|
| Clearly heard clips (98): right word passes | 96.9% |
| Clearly heard clips: another word rejected, word in the list / not in the list | 99.5% / 99.0% |
| All clips: another word rejected, word in the list / not in the list | 98.9% / 98.4% |
| All clips: right word said correctly passes | 42.6% |
| All clips: right word mispronounced passes | 11.0% |

"Not in the list" is simulated by removing the spoken word from the competitors. Scoring all 100 words
and trimming adds about 8 ms per word (20 test clips, laptop CPU).

## What this does not show

- **The check holds back many noisy corpus clips.** Only 43% of correctly said validation words pass,
  because the recogniser cannot match most corpus clips to their word (it hears the consonants exactly
  in 14% of them). The app then asks for another take instead of guessing. How often a real learner on a
  laptop passes has not been measured on new recordings.
- **Mispronounced words are often held back too** (11% pass): many of them are far from the word, not
  only a swapped target letter.
- **The check does not make the classifier more accurate** on the clips it lets through (validation
  macro-F1 was not consistently higher). Its job is narrower: never score a recording of something else.
