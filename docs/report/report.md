<div class="title-block">
<div class="course">DSAI 456 Speech Recognition &middot; Zewail City of Science, Technology and Innovation</div>
<div class="title">FushaCoach Mini</div>
<div class="subtitle">Word-level pronunciation feedback on two hard MSA contrasts<br>Week 10 report: working system, training curves and quantitative comparison</div>
<div class="authors">Moamen Elsayed Elsharkawy (202202015) &middot; Mariam Samir (202200562) &middot; Aya Selim Elgendy (202202258) &middot; Karim Wael (202202212)</div>
<div class="meta">Instructor: Dr. Mohamed Ghalwash &middot; 18 December 2026 &middot; Code: github.com/MariamSamir99/fusha-coach-mini</div>
</div>

<div class="abstract">
<p><span class="label">Summary.</span> FushaCoach Mini gives a learner one judgement on a spoken Modern Standard Arabic word that practises one of two hard contrasts, <bdi lang="ar">ح</bdi>/<bdi lang="ar">هـ</bdi> (/ħ/ versus /h/) and <bdi lang="ar">ص</bdi>/<bdi lang="ar">س</bdi> (/sˤ/ versus /s/). A frozen wav2vec2 phoneme recogniser decodes the recording, a CTC alignment locates the target consonant, and a small calibrated classifier turns 16 posterior and alignment features into <i>correct</i>, <i>needs practice</i> or <i>uncertain</i>. All choices were made on validation data; the speaker-disjoint test set was evaluated once.</p>
<p><span class="label">Result.</span> Mean macro-F1 over the two contrasts rose from 0.429 (directly decoded baseline) to 0.503 (+7.3 points); at word level from 0.420 to 0.503 (+8.4 points, 95% speaker-bootstrap CI +2.4 to +13.6). The gain is one-sided: correct words flagged as wrong fell from 54% to 18%, but the share of mispronounced words caught also fell, from 57% to 19%. The system is therefore a conservative tutor, not a sensitive error detector. It runs as a web app (FastAPI server and a single-page interface) in a CPU Docker image (mean 0.28 s per word) and returns the same decision as the evaluation on all 323 test rows.</p>
</div>

# 1. Positioning and research question

Computer-assisted pronunciation training needs more than a transcript: a learner who says <bdi lang="ar">هـ</bdi> for <bdi lang="ar">ح</bdi> can still produce text that looks right. Phone-level scoring with posterior evidence goes back to Goodness of Pronunciation [1], and Arabic mispronunciation detection and diagnosis has been studied with non-native speakers [2]. Our contribution is not a new detector. It is a small, reproducible educational system for two contrasts, with an honest evaluation on unseen speakers and conservative feedback.

**Research question (proposal, week 4).** Can a lightweight calibration layer on top of a frozen phoneme recogniser improve mispronunciation-detection macro-F1 over the recogniser's directly decoded decision, on speakers it has never seen?

**What changed since the proposal, and why.**

- **Corpus.** The proposal named L2-KSU as the primary corpus. During the data audit its download returned HTTP 403 (account email not yet verified), so the team moved to the open corpus `MON3EMPASHA/arabic_mispronunciation_dataset` to unblock the pipeline (decision log, 26 November). A separate L2-KSU pipeline exists in the repository as a cross-dataset experiment; its split is provisional and none of its numbers appear in this report.
- **Population.** The proposal targets adult non-native learners. The working corpus documents neither speaker ages nor first language, so every result here describes this corpus's speakers, not a verified non-native population. We state the change openly, as the proposal's risk plan requires.
- **Unit of prediction.** The corpus labels whole words, not phonemes. A listening audit (section 2.3) found that only 17% of labelled errors fall on the target consonant. The system therefore judges the **word**, with the evidence centred on the target letter, and never claims that a specific sound was wrong.

Responsibilities followed the proposal: Member A data audit and splits, Member B recogniser, alignment and features, Member C classifier, evaluation and error analysis, Member D demo, integration testing and packaging.

# 2. Data

## 2.1 Corpus and audit

<table>
<tr><th>Item</th><th>Value</th></tr>
<tr><td>Source</td><td><code>MON3EMPASHA/arabic_mispronunciation_dataset</code> (Hugging Face, open, no gate) [5]</td></tr>
<tr><td>Licence</td><td>Not declared. Used for local research only; no audio, features or recogniser weights are redistributed</td></tr>
<tr><td>Recordings</td><td>4,841 (one 0-byte file removed), 100 distinct words, 0.90 h, 16 kHz mono WAV</td></tr>
<tr><td>Speakers</td><td>79 speaker ids, merged into 78 groups (section 2.2)</td></tr>
<tr><td>Labels</td><td>Word-level: 686 mispronounced, 4,155 correct (14.2% positive)</td></tr>
<tr><td>Duration</td><td>median 0.63 s, max 3.81 s; 0 broken or missing files</td></tr>
<tr><td>Target words</td><td><bdi lang="ar">ح</bdi>/<bdi lang="ar">هـ</bdi> (H): 15 words, 764 recordings, 111 errors (14.5%). <bdi lang="ar">ص</bdi>/<bdi lang="ar">س</bdi> (S): 23 words, 975 recordings, 123 errors (12.6%)</td></tr>
</table>
<div class="tcap"><b>Table 1.</b> Data audit (Member A, <code>member_a/FINAL_SUMMARY.md</code>). A word containing both target letters, for example <bdi lang="ar">صباح</bdi>, counts once per contrast.</div>

## 2.2 Integrity finding and frozen split

Hashing every file found **50 byte-identical recordings** filed under two speaker ids (`speaker_62_b_50` and `speaker_64_b_50`), and in the first split release every one of the 50 pairs sat in different splits: the same audio was in train and in test. The two ids are now one speaker group, and the split is built per group (79 ids, 78 groups). After the fix, cross-split duplicates are 0, and the split script refuses to run if duplicates span speaker ids without a group map.

<table>
<tr><th>Split</th><th class="num">Groups</th><th class="num">Recordings</th><th class="num">Mispronounced</th><th class="num">H rows / errors</th><th class="num">S rows / errors</th></tr>
<tr><td>Train</td><td class="num">47</td><td class="num">2,957</td><td class="num">404</td><td class="num">469 / 62</td><td class="num">587 / 71</td></tr>
<tr><td>Validation</td><td class="num">14</td><td class="num">984</td><td class="num">136</td><td class="num">158 / 23</td><td class="num">202 / 31</td></tr>
<tr><td>Test</td><td class="num">17</td><td class="num">900</td><td class="num">146</td><td class="num">137 / 26</td><td class="num">186 / 21</td></tr>
</table>
<div class="tcap"><b>Table 2.</b> Speaker-group-disjoint split, seed 42, 60/20/20, frozen with sha256 <code>4fddfab7...</code> (<code>data/splits.csv.sha256</code>). The modelling unit is one row per (recording, contrast): test has 323 contrast rows from 292 recordings, of which 42 are mispronounced.</div>

## 2.3 Label quality and the F1 ceiling

A team member listened to 30 held-out clips labelled *mispronounced*: 5 (17%) had the error on the target consonant, 13 (43%) had it elsewhere in the word, 8 (27%) sounded correct and 4 were unsure. A reverse check of 20 clips labelled *correct* found 14 correct, 2 mispronounced and 4 unsure (87.5% agreement excluding unsure). The noise is asymmetric: the corpus over-marks errors. The estimated precision of the positive labels is 0.60 to 0.73, which caps the macro-F1 any model can reach on this corpus at roughly 0.75 to 0.80. With n = 30 the audit itself carries roughly ±13 points of uncertainty.

# 3. System

<figure>
<div class="flow">
<div class="box"><b>1. Preprocess</b>mono, resample to 16 kHz, trim outer silence (1% of peak, 40 ms kept), cap 6 s, peak-normalise</div><div class="arrow">&rarr;</div>
<div class="box"><b>2. Recognise</b>frozen wav2vec2 Arabic phoneme CTC model, CPU fp32, batch size 1</div><div class="arrow">&rarr;</div>
<div class="box"><b>3. Align</b>greedy CTC decode, consonant-only Levenshtein alignment to the canonical phonemes of the prompt</div><div class="arrow">&rarr;</div>
<div class="box"><b>4. Features</b>16 posterior, confidence and alignment features of the target consonant</div><div class="arrow">&rarr;</div>
<div class="box"><b>5. Decide</b>calibrated classifier per contrast, validation threshold and abstention band</div>
</div>
<figcaption><b>Figure 1.</b> One pipeline serves evaluation and the demo: <code>member_b</code> (steps 1 to 4), <code>member_c</code> (step 5), <code>member_d/pipeline.py</code> and <code>app.py</code> call the same functions.</figcaption>
</figure>

**Recogniser.** `MostafaMaroof/wav2vec2-arabic-phoneme-asr` [3, 4], pinned to revision `9c2bc0bc`, frozen, run in float32 on CPU. Batched inference pads clips and changes the logits slightly, so every reported number uses batch size 1, exactly as the demo does.

**Alignment.** The prompt is mapped to a hand-curated canonical phoneme sequence (Halabi-style tokens, for example H = <bdi lang="ar">ح</bdi>, h = <bdi lang="ar">هـ</bdi>, S = <bdi lang="ar">ص</bdi>, s = <bdi lang="ar">س</bdi>). A consonant-only edit alignment between the canonical sequence and the greedy CTC token spans finds the frames of the target. This is greedy decoding plus edit alignment, not forced Viterbi alignment. As a diagnostic, the canonical-reference phone edit rate is 0.59 on train and 0.65 on validation; it measures distance to the dictionary form, not true phone error rate, because the corpus has no phonetic transcriptions.

**Baseline (Member B).** Flag the word if the decoded phones substitute or delete the target consonant. Its score for ranking is 1 &minus; p<sub>correct</sub>, an uncalibrated confidence proxy.

**Features.** For the target consonant: posterior mass of the expected phone and of its competitor, their margin and ratio, mean maximum confidence, entropy, neighbour confidence, alignment success, local deletions, insertions and substitutions, frame count, relative position, clip duration, frame count of the clip and energy (`docs/features.md`). Metadata never enters the classifier; scalers are fitted on train only.

**Classifier and selection (Member C).** Per contrast we compared logistic regression (C from 0.001 to 100) with a small MLP (hidden layers (32), (64), (64, 32); L2 alpha 0.001 to 0.1; learning rates 0.0003 to 0.003; early stopping), 34 configurations in total (`runs/final/experiments.csv`). Because the threshold is tuned afterwards, selection used **validation average precision**, which does not depend on a threshold; the MLP had to beat the best logistic regression by at least 0.01 AP. An earlier selection by macro-F1 at a fixed 0.5 picked an S model stopped after 6 epochs with lower AP; we changed the criterion before the test set was opened and logged the change.

<table>
<tr><th>Contrast</th><th>Chosen model</th><th class="num">Val AP (best LR / chosen)</th><th class="num">Threshold</th><th class="num">Abstention band</th></tr>
<tr><td>H <bdi lang="ar">ح</bdi>/<bdi lang="ar">هـ</bdi></td><td>MLP, hidden (64), alpha 0.001, lr 0.003, epoch 9</td><td class="num">0.389 / 0.508</td><td class="num">0.72</td><td class="num">&plusmn;0.03</td></tr>
<tr><td>S <bdi lang="ar">ص</bdi>/<bdi lang="ar">س</bdi></td><td>Logistic regression, C = 0.01</td><td class="num">0.322 / 0.322</td><td class="num">0.62</td><td class="num">0 (none)</td></tr>
</table>
<div class="tcap"><b>Table 3.</b> Frozen configuration (<code>runs/final/config.json</code>). Threshold = argmax of validation macro-F1. Band = the one that maximises validation macro-F1 on answered rows with at least 85% coverage; inside the band the app answers <i>uncertain, please retry</i>. For S the best MLP reached 0.316 AP, below logistic regression.</div>

# 4. Training and validation curves

<figure>
<img src="../../runs/final/curves/H_loss_curve.png" alt="H loss curves">
<figcaption><b>Figure 2.</b> H: MLP log loss per epoch (left; the dashed line marks the early-stopped epoch 9) and logistic regression loss per L-BFGS iteration (right). Logistic regression is not trained in epochs, so its convergence is plotted against solver iterations.</figcaption>
</figure>

<figure>
<div class="row"><img src="../../runs/final/curves/H_f1_curve.png" alt="H validation score per epoch"><img src="../../runs/final/curves/S_f1_curve.png" alt="S validation score per epoch"></div>
<figcaption><b>Figure 3.</b> Validation score per MLP epoch. H (left): average precision, the selection metric, peaks at epoch 9 while macro-F1 at 0.5 keeps rising, so the two metrics disagree on when to stop. S (right): validation AP is highest after the first epoch and falls afterwards, so longer training does not improve ranking on 587 training rows; S uses logistic regression, whose validation AP is higher.</figcaption>
</figure>

<figure>
<div class="row"><img src="../../runs/final/curves/H_learning_curve.png" alt="H learning curve"><img src="../../runs/final/curves/S_learning_curve.png" alt="S learning curve"></div>
<figcaption><b>Figure 4.</b> Learning curves: validation AP against the share of training speaker groups used (mean and standard deviation over 3 seeds). Both are still rising at 100%, with wide error bars, which suggests that more training speakers would help.</figcaption>
</figure>

<figure>
<img src="../../runs/final/curves/H_threshold_abstention.png" alt="H threshold and abstention" style="width:82%">
<img src="../../runs/final/curves/S_threshold_abstention.png" alt="S threshold and abstention" style="width:82%">
<figcaption><b>Figure 5.</b> Decision threshold and abstention band chosen on validation (H top, S bottom). Each row shows macro-F1 against the threshold, then answered macro-F1 and coverage against the band width. For S, abstaining did not raise validation macro-F1, so the band is 0.</figcaption>
</figure>

<figure>
<img src="../../runs/final/curves/H_pr_roc.png" alt="H PR and ROC" style="width:82%">
<img src="../../runs/final/curves/S_pr_roc.png" alt="S PR and ROC" style="width:82%">
<figcaption><b>Figure 6.</b> Validation precision-recall and ROC curves (H top, S bottom) of the classifier against the baseline score, with the baseline's fixed decision as a dot. Validation AP: H 0.508 against 0.193 for the baseline score; S 0.322 against 0.260.</figcaption>
</figure>

On validation, macro-F1 rose from 0.517 to 0.753 for H and from 0.396 to 0.597 for S. Section 5 shows that these validation numbers were optimistic.

# 5. Results on the held-out test set

The test set (17 speaker groups never seen in training or selection) was evaluated **once**, after every choice above was frozen; `runs/final/TEST_EVALUATED.json` records the run and the training script now refuses to overwrite `runs/final`.

<table>
<tr><th>Unit</th><th class="num">Rows</th><th class="num">Errors</th><th class="num">Baseline macro-F1</th><th class="num">Calibrated macro-F1</th><th class="num">&Delta; (points)</th><th class="num">95% CI of &Delta;</th><th class="num">Coverage</th></tr>
<tr><td>H <bdi lang="ar">ح</bdi>/<bdi lang="ar">هـ</bdi></td><td class="num">137</td><td class="num">26</td><td class="num">0.485</td><td class="num">0.513</td><td class="num">+2.8</td><td class="num">&minus;7.1 to +11.1</td><td class="num">95%</td></tr>
<tr><td>S <bdi lang="ar">ص</bdi>/<bdi lang="ar">س</bdi></td><td class="num">186</td><td class="num">21</td><td class="num">0.374</td><td class="num">0.492</td><td class="num">+11.9</td><td class="num">+4.6 to +18.6</td><td class="num">100%</td></tr>
<tr><td><b>Mean of H and S</b> (primary metric)</td><td class="num"></td><td class="num"></td><td class="num">0.429</td><td class="num">0.503</td><td class="num">+7.3</td><td class="num"></td><td class="num"></td></tr>
<tr><td><b>Word</b> (one row per recording)</td><td class="num">292</td><td class="num">42</td><td class="num">0.420</td><td class="num">0.503</td><td class="num">+8.4</td><td class="num">+2.4 to +13.6</td><td class="num"></td></tr>
</table>
<div class="tcap"><b>Table 4.</b> Test macro-F1 (<code>runs/final/comparison.md</code>). CIs come from a 1,000-resample bootstrap over speaker groups. A word is flagged if any of its contrast rows is flagged. On the 130 answered H rows, macro-F1 is 0.527; 7 of 323 rows (2.2%) were answered <i>uncertain</i>.</div>

<table>
<tr><th>Unit</th><th class="num">False rejection rate (base / ours)</th><th class="num">Error recall (base / ours)</th><th class="num">Error precision (base / ours)</th><th class="num">Error-class F1 (base / ours)</th><th class="num">Test AP (base score / ours)</th></tr>
<tr><td>H</td><td class="num">0.414 / 0.126</td><td class="num">0.462 / 0.154</td><td class="num">0.207 / 0.222</td><td class="num">0.286 / 0.182</td><td class="num">0.221 / 0.265</td></tr>
<tr><td>S</td><td class="num">0.636 / 0.194</td><td class="num">0.762 / 0.190</td><td class="num">0.132 / 0.111</td><td class="num">0.225 / 0.140</td><td class="num">0.177 / 0.135</td></tr>
<tr><td><b>Word</b></td><td class="num">0.540 / 0.180</td><td class="num">0.571 / 0.190</td><td class="num">0.151 / 0.151</td><td class="num">0.239 / 0.168</td><td class="num"></td></tr>
</table>
<div class="tcap"><b>Table 5.</b> Per-class behaviour on test. False rejection rate = share of correct recordings flagged as mispronounced; error recall = share of mispronounced recordings caught. Word-level confusion matrices [[correct kept, correct flagged], [errors missed, errors caught]]: baseline [[115, 135], [18, 24]], calibrated [[205, 45], [34, 8]].</div>

**Reading the results.**

- **The answer to the research question is a qualified yes.** Macro-F1 improves on both contrasts and at word level, and the word-level interval excludes zero. The H gain alone is within noise.
- **The gain comes from the correct class.** The baseline flags more than half of all correct words; the classifier flags 18%. It also catches far fewer real errors (19% against 57%), and error-class F1 falls on both contrasts. For a beginner, being told "wrong" for a correct word half of the time is the worse failure, so we keep this operating point, but the trade-off must be read as it is.
- **The threshold-free comparison is mixed.** On test, AP improved for H (0.265 against 0.221) and fell for S (0.135 against 0.177). The S logistic regression ranks words worse than the raw posterior score on new speakers; its macro-F1 gain comes from the tuned threshold. Part of the overall gain may therefore come from threshold tuning rather than from the features, and the fair next comparison is the baseline score with its own validation-tuned threshold.
- **Validation was optimistic.** H validation macro-F1 was 0.753 against 0.513 on test. The model, the stopping epoch and the threshold were all chosen on 158 validation rows with 23 errors, which is too few to estimate a threshold precisely.
- **The ceiling matters.** With positive-label precision near 0.60 to 0.73 (section 2.3), a perfect system would score roughly 0.75 to 0.80 macro-F1 on these labels.

# 6. Failure analysis

We triaged the 20 most confident errors of the calibrated classifier on test (answered rows only, `member_c/failure_analysis_words.md`). 19 of the 20 are **missed errors** and 1 is a false rejection, which matches Table 5.

<table>
<tr><th>Category (assigned from the features)</th><th class="num">Count</th><th>Example</th></tr>
<tr><td>Recogniser heard the target as correct: p<sub>correct</sub> high, competitor near 0, alignment found</td><td class="num">16</td><td><bdi lang="ar">لحظة</bdi> labelled mispronounced, p<sub>correct</sub> = 0.997, p(mis) = 0.086</td></tr>
<tr><td>Low-confidence acoustic evidence</td><td class="num">2</td><td><bdi lang="ar">الحياة</bdi>: p<sub>correct</sub> 0.000, competitor 0.969, yet p(mis) 0.121</td></tr>
<tr><td>Alignment failed: target not found in the decoded phones</td><td class="num">2</td><td><bdi lang="ar">الهاتف</bdi> labelled correct, flagged at 0.991</td></tr>
</table>
<div class="tcap"><b>Table 6.</b> Automatic triage of the 20 most confident test errors. The categories come from the feature values, not from listening.</div>

The dominant pattern is consistent with the label audit: when the corpus marks a word as mispronounced, the target consonant is usually not where the error is (17% in the audit), so a classifier built on target-consonant evidence correctly hears a good <bdi lang="ar">ح</bdi> and misses an error elsewhere in the word. Two other explanations remain open: label noise (27% of audited positives sounded correct) and the recogniser normalising a learner's sound towards the expected phoneme. Separating them requires listening to these 20 clips, which the proposal asks for and which is still to do; the categories above are hypotheses, not verdicts.

# 7. The working system

<figure>
<img src="figures/app_screenshot.png" alt="FushaCoach Mini app" style="width:62%">
<figcaption><b>Figure 7.</b> The web app running from the Docker image, after uploading a held-out test recording of <bdi lang="ar">الحقيقة</bdi> labelled mispronounced. The target letter is highlighted inside the word; the result shows the decision, a gauge with the probability, the validation decision line and the uncertain band, the articulation tip, and the waveform with the frames the recogniser assigned to the target.</figcaption>
</figure>

**Interface.** The learner picks one of 16 practice words (8 per contrast, chosen by Member A from observed error frequency), taps once to record (recording stops by itself after 4 s and is checked straight away) or uploads a file, and receives *correct*, *needs practice* or *uncertain, try again*, plus one English articulation tip. A recording that does not sound like the word on the screen is not scored at all (below). Every failure (blocked or missing microphone, empty, silent or unreadable audio, server not running) returns a plain-language message instead of an empty screen. The wording follows the unit of prediction: "The word was likely mispronounced. Start with the highlighted sound", never "your <bdi lang="ar">ح</bdi> was wrong". Recordings are written to a temporary file only while they are scored and deleted straight afterwards; nothing is stored.

**Live-recording guards.** A laptop test showed two gaps between the corpus and a live microphone take, and two guards now run before the classifier, in the app only (`member_d/checks.py`; the classifier, its thresholds and the test results are unchanged). *Silence trim:* a take is 2 to 4 s of room noise around the word, while corpus clips are cut to about 0.6 s, and duration and energy are classifier features. On validation clips padded like a microphone take, mean macro-F1 falls from 0.675 to 0.249; after the trim it is 0.624. *Word check:* the classifier never checks that the shown word was said, so another word could be scored as correct. The app now scores a take only if the shown word explains it well (CTC log-likelihood per phone, the judged contrast merged) and no other word of the 100-word vocabulary explains it clearly better. Fitted on train clips the recogniser hears clearly, it rejects 98 to 99% of other words on validation and passes 97% of clearly heard right words, but only 43% of all correctly said corpus words: the app asks for another take rather than score a recording it cannot match to the word (`member_d/checks_report.md`). Both guards together add about 8 ms per word.

**Demo equals evaluation.** `member_d/integration_test.py --all` runs all 323 test rows through the demo code path and compares them with the evaluation output. On the evaluation machine: 0 mismatches, largest probability difference 2.2&times;10<sup>&minus;16</sup>. Inside the Docker container (Linux): the same 323 decisions, with probabilities differing by at most 1.4&times;10<sup>&minus;5</sup> because of different CPU kernels. `member_d/app_check.py` then sends held-out clips through the app's HTTP API exactly as the browser does: clips the live-recording guards let through get the same decisions and probabilities, and the same clips sent while a different word is shown come back as "not the word".

<table>
<tr><th>Stage</th><th class="num">Mean (ms)</th><th class="num">p95 (ms)</th></tr>
<tr><td>Preprocess</td><td class="num">0.5</td><td class="num">0.8</td></tr>
<tr><td>Recogniser inference</td><td class="num">278.6</td><td class="num">467.7</td></tr>
<tr><td>Features</td><td class="num">0.6</td><td class="num">0.7</td></tr>
<tr><td>Classify</td><td class="num">0.7</td><td class="num">1.1</td></tr>
<tr><td><b>Total per word</b></td><td class="num"><b>280.4</b></td><td class="num"><b>470.0</b></td></tr>
</table>
<div class="tcap"><b>Table 7.</b> Latency, one request at a time on a laptop CPU (8 logical cores), 50 test clips (median 0.58 s of audio). Loading the models takes 8.2 s once at start-up (about 5 s inside the container).</div>

**Packaging.** A CPU Docker image (`python:3.12-slim`, torch 2.15.0 CPU, transformers 4.57.3, scikit-learn 1.9.1, FastAPI 0.163.2 and uvicorn 0.58.0) bakes in the pinned recogniser at build time, runs offline as a non-root user and exposes a health check. It holds no audio, annotation or feature file of the corpus. The image is about 5.6 GB, mostly torch and the 1.26 GB recogniser.

```text
docker build -t fusha-coach-mini .
docker run --rm -p 7860:7860 fusha-coach-mini      # then open http://localhost:7860
```

# 8. Limitations and ethics

- **Population and licence.** The corpus documents neither speaker ages nor first language, and declares no licence. Results describe this corpus's speakers; no published claim should rely on them until a licensed, documented corpus (for example L2-KSU [6]) is run through the same pipeline.
- **Word-level labels.** The system cannot say which sound was wrong, only that the word likely was; the highlighted letter is guidance, not a diagnosis.
- **Small test set.** 42 mispronounced test words, 26 H and 21 S error rows. Differences of a few points are noise, as the H interval shows.
- **Fairness of the baseline.** The baseline is a fixed decision rule with no tuned threshold. A tuned-threshold baseline is the next control.
- **Live recordings.** The guards were fitted and measured on corpus clips; how often a real learner on a laptop passes the word check has not been measured on new recordings.
- **Recogniser errors look like learner errors.** A frozen recogniser can normalise or mishear sounds; the abstention band and the conservative wording reduce, but do not remove, misleading feedback.
- **Ethics.** No new recordings were collected. No audio, features or recogniser weights are in the repository or the image; only the two small fitted classifiers and per-recording scores against the corpus's own file names are committed, the same exposure as the frozen split file. The app states that it is a research prototype, not a certified assessment.

# 9. Reproducibility

Every number above comes from files in the repository: `runs/final/` (configuration, metrics, curves, test predictions), `member_a/` (audit, split, label checks) and `member_d/` (integration and latency reports). Pins: split sha256 `4fddfab74f736dac...`, recogniser revision `9c2bc0bc8a8eff1bbd1ea529cfedd9e6da95eefc`, feature table sha256 `22752a3f...`, seed 42. With the corpus in `data/raw`, `.\run_all.ps1` (Windows) or `bash run_all.sh` runs the tests, the baseline and features, the classifier (skipped once the test set has been evaluated), the integration test and the app. Decisions and their reasons are logged in `docs/decisions.md`.

# 10. Conclusion and next steps

A frozen phoneme recogniser plus a 16-feature calibrated classifier improves macro-F1 over the recogniser's own decision on unseen speakers (+8.4 points at word level), and the improvement is real but one-sided: the system stops rejecting most correct learners and, in exchange, catches far fewer errors. The working app gives exactly the decisions that were evaluated, in about 0.3 s per word on a CPU, and refuses to score a recording that does not sound like the word shown.

Next steps, in order of expected value: (1) add the tuned-threshold baseline on validation, to separate what the features contribute from what the threshold contributes; (2) listen to the 20 failure cases and the abstained rows; (3) run the same pipeline on L2-KSU, whose phone-level annotations match the original phoneme-level question; (4) add training speakers, since the learning curves are still rising.

<div class="refs">

# References

<p>[1] S. M. Witt and S. J. Young, "Phone-level pronunciation scoring and assessment for interactive language learning," <i>Speech Communication</i>, 30(2-3), 95-108, 2000.</p>
<p>[2] N. Alrashoudi, H. Al-Khalifa and Y. Alotaibi, "Improving mispronunciation detection and diagnosis for non-native learners of the Arabic language," <i>Discover Computing</i>, 28, article 1, 2025.</p>
<p>[3] A. Baevski, Y. Zhou, A. Mohamed and M. Auli, "wav2vec 2.0: A framework for self-supervised learning of speech representations," <i>NeurIPS</i>, 2020.</p>
<p>[4] MostafaMaroof, "wav2vec2-arabic-phoneme-asr," Hugging Face model card, revision 9c2bc0bc, accessed October 2026.</p>
<p>[5] MON3EMPASHA, "arabic_mispronunciation_dataset," Hugging Face dataset card, accessed November 2026.</p>
<p>[6] IWAN, "L2-KSU: Arabic mispronunciation detection and diagnosis dataset," Hugging Face dataset card, accessed October 2026.</p>

</div>
