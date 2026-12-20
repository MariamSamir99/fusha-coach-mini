"""
Build the FushaCoach Mini presentation (16:9 PPTX) from the project's own
artefacts: runs/final/curves/*.png, docs/report/figures/app_screenshot.png,
and the numbers recorded in runs/final/comparison.md and docs/report/report.md.

Run from the repository root:
    python docs/slides/build_deck.py
    -> docs/slides/FushaCoach_Mini_Slides.pptx
"""

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "FushaCoach_Mini_Slides.pptx"
CURVES = ROOT / "runs" / "final" / "curves"
SHOT = ROOT / "docs" / "report" / "figures" / "app_screenshot.png"

# ----------------------------------------------------------------- palette
NAVY = RGBColor(0x12, 0x2B, 0x45)
TEAL = RGBColor(0x14, 0x7D, 0x7A)
GOLD = RGBColor(0xC8, 0x86, 0x1E)
INK = RGBColor(0x1F, 0x2A, 0x37)
GREY = RGBColor(0x5C, 0x67, 0x74)
LIGHT = RGBColor(0xF2, 0xF6, 0xF9)
PALE_TEAL = RGBColor(0xE6, 0xF2, 0xF1)
PALE_GOLD = RGBColor(0xFB, 0xF3, 0xE3)
LINE = RGBColor(0xD9, 0xE2, 0xEA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "Segoe UI"
SW, SH = 13.333, 7.5

prs = Presentation()
prs.slide_width = Inches(SW)
prs.slide_height = Inches(SH)
BLANK = prs.slide_layouts[6]


# ----------------------------------------------------------------- helpers
def add_slide():
    return prs.slides.add_slide(BLANK)


def textbox(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    return tf


def fmt(p, text, size=16, color=INK, bold=False, italic=False, space_after=4,
        align=PP_ALIGN.LEFT, line_spacing=1.0):
    p.text = ""
    p.alignment = align
    p.line_spacing = line_spacing
    p.space_after = Pt(space_after)
    run = p.add_run()
    run.text = text
    f = run.font
    f.name = FONT
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color
    return p


def title(slide, text, sub=None):
    tf = textbox(slide, 0.55, 0.32, 12.25, 0.72, anchor=MSO_ANCHOR.MIDDLE)
    fmt(tf.paragraphs[0], text, size=26, color=NAVY, bold=True, space_after=0)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.06),
                                 Inches(1.5), Inches(0.055))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()
    if sub:
        stf = textbox(slide, 0.55, 1.17, 12.25, 0.32)
        fmt(stf.paragraphs[0], sub, size=12.5, color=GREY, italic=True, space_after=0)


def bullets(slide, x, y, w, h, items, size=17, color=INK, gap=7, line_spacing=1.05):
    """items: str (level 0), or (str, 1) for a sub-bullet, or (str, level, color)."""
    tf = textbox(slide, x, y, w, h)
    first = True
    for item in items:
        if isinstance(item, str):
            text, level, col = item, 0, color
        elif len(item) == 2:
            text, level = item
            col = color
        else:
            text, level, col = item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        if level == 0:
            prefix, sz, bold = "\u25AA  ", size, False
        else:
            prefix, sz, bold = "      \u2013  ", size - 1.5, False
        fmt(p, prefix + text, size=sz, color=col, bold=bold, space_after=gap,
            line_spacing=line_spacing)
    return tf


def card(slide, x, y, w, h, number, label, num_color=NAVY, fill=LIGHT):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
    shp.adjustments[0] = 0.09
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = LINE
    shp.line.width = Pt(1)
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    fmt(tf.paragraphs[0], number, size=25, bold=True, color=num_color,
        align=PP_ALIGN.CENTER, space_after=1)
    p2 = tf.add_paragraph()
    fmt(p2, label, size=11, color=GREY, align=PP_ALIGN.CENTER, space_after=0,
        line_spacing=0.95)


def callout(slide, x, y, w, h, text, size=16, fill=PALE_TEAL, line=TEAL,
            color=NAVY, bold=True, italic=False):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
    shp.adjustments[0] = 0.06
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = line
    shp.line.width = Pt(1.25)
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.18)
    tf.margin_top = tf.margin_bottom = Inches(0.06)
    fmt(tf.paragraphs[0], text, size=size, bold=bold, italic=italic, color=color,
        align=PP_ALIGN.CENTER, space_after=0, line_spacing=1.0)


def table(slide, rows, x, y, w, col_widths=None, font_size=13.5, row_h=0.36,
          header=True, aligns=None, header_size=None, first_col_bold=False):
    nrows, ncols = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(w),
                                   Inches(row_h * nrows))
    tbl = shape.table
    tbl.first_row = header
    tbl.horz_banding = False
    if col_widths:
        total = sum(col_widths)
        for j, cw in enumerate(col_widths):
            tbl.columns[j].width = Inches(w * cw / total)
    for i in range(nrows):
        tbl.rows[i].height = Inches(row_h)
        for j in range(ncols):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            is_head = header and i == 0
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if is_head else (
                RGBColor(0xF6, 0xF8, 0xFB) if i % 2 == 0 else WHITE)
            p = cell.text_frame.paragraphs[0]
            cell.text_frame.word_wrap = True
            al = PP_ALIGN.LEFT
            if aligns and aligns[j] == "c":
                al = PP_ALIGN.CENTER
            elif aligns and aligns[j] == "r":
                al = PP_ALIGN.RIGHT
            fmt(p, str(rows[i][j]), size=(header_size or font_size) if is_head else font_size,
                bold=is_head or (first_col_bold and j == 0),
                color=WHITE if is_head else INK, align=al, space_after=0)
    return shape


def picture(slide, path, x, y, w, h, border=True):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    left = x + (w - pw) / 2
    top = y + (h - ph) / 2
    pic = slide.shapes.add_picture(str(path), Emu(int(Inches(left))),
                                   Emu(int(Inches(top))),
                                   Emu(int(Inches(pw))), Emu(int(Inches(ph))))
    if border:
        ln = pic.line
        ln.color.rgb = LINE
        ln.width = Pt(0.75)
    return pic


def footer(slide, index, total):
    tf = textbox(slide, 0.55, 7.1, 8.8, 0.26)
    fmt(tf.paragraphs[0], "FushaCoach Mini  ·  Speech Recognition  ·  Zewail City of Science, Technology and Innovation",
        size=9.5, color=GREY, space_after=0)
    nf = textbox(slide, 11.9, 7.1, 0.9, 0.26)
    fmt(nf.paragraphs[0], f"{index} / {total}", size=9.5, color=GREY,
        align=PP_ALIGN.RIGHT, space_after=0)


# ================================================================ slide 1: title
s = add_slide()
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(2.55), Inches(1.6), Inches(0.07))
accent.fill.solid()
accent.fill.fore_color.rgb = TEAL
accent.line.fill.background()

tf = textbox(s, 0.85, 2.8, 11.6, 1.0)
fmt(tf.paragraphs[0], "FushaCoach Mini", size=54, color=WHITE, bold=True, space_after=0)

tf = textbox(s, 0.85, 3.85, 11.2, 0.8)
fmt(tf.paragraphs[0],
    "Targeted pronunciation feedback for non-native learners of Modern Standard Arabic",
    size=21, color=RGBColor(0xCF, 0xE3, 0xE2), space_after=0)

tf = textbox(s, 0.85, 5.35, 11.6, 1.4)
fmt(tf.paragraphs[0], "Speech Recognition — Course Project  ·  Zewail City of Science, Technology and Innovation",
    size=13, color=RGBColor(0xA9, 0xBC, 0xCB), space_after=6)
fmt(tf.add_paragraph(), "Mariam Samir (202200562)   ·   Aya Selim Elgendy (202202258)   ·   "
                         "Karim Wael (202202212)   ·   Moamen Elsayed Elsharkawy (202202015)",
    size=13, color=RGBColor(0xA9, 0xBC, 0xCB), space_after=6)
fmt(tf.add_paragraph(), "December 2026", size=12, color=RGBColor(0x7F, 0x96, 0xA9), space_after=0)

# ================================================================ slide 2: problem
s = add_slide()
title(s, "The problem: right text, wrong sound")
bullets(s, 0.55, 1.5, 7.45, 3.6, [
    "ASR returns text — not pronunciation quality. A learner can say “هَليب” instead of “حَليب”, and the transcript still looks plausible.",
    "Two contrasts are hard for beginner learners of Modern Standard Arabic:",
    ("ح /ħ/ (constricted, deep)  vs  هـ /h/ (light breath from the glottis)", 1),
    ("ص /sˤ/ (emphatic, dark, backed)  vs  س /s/ (plain, front sibilant)", 1),
    "A general recogniser can normalise the learner’s sound toward the expected word; the error disappears in the text.",
    "The learner needs one actionable judgement on one word — not a dialect or grammar lecture.",
], size=16.5, gap=8)
card(s, 8.35, 1.55, 4.45, 1.35, "ح  /  هـ", "contrast H — voiceless fricatives", num_color=TEAL)
card(s, 8.35, 3.05, 4.45, 1.35, "ص  /  س", "contrast S — sibilants", num_color=TEAL)
callout(s, 0.55, 5.55, 12.25, 0.85,
        "Goal: given a prompted word and a recording, judge the word —  correct · needs practice · uncertain",
        size=17)

# ================================================================ slide 3: RQ and scope
s = add_slide()
title(s, "Research question and scope")
callout(s, 0.55, 1.45, 12.25, 1.15,
        "Does a light, calibrated classifier over a frozen phoneme recogniser improve\n"
        "mispronunciation-detection macro-F1 over direct decoding — on speakers never seen in training?",
        size=18, fill=PALE_TEAL, line=TEAL)
bullets(s, 0.55, 2.95, 6.0, 3.3, [
    "Two contrasts only: ح/هـ and ص/س",
    "16 practice prompts — 8 per contrast, chosen by observed error frequency",
    "English corrective feedback, one-page web demo",
    "Research vs. engineering: 70% rigorous evaluation · 30% demo usability",
], size=16.5, gap=9)
bullets(s, 6.95, 2.95, 5.85, 3.3, [
    "Speaker-disjoint train / validation / test — group-level split",
    "Every choice (model, threshold, abstention band) made on validation",
    "The test split is evaluated exactly once",
    "Report the F1 ceiling imposed by label quality next to every result",
], size=16.5, gap=9)

# ================================================================ slide 4: data
s = add_slide()
title(s, "Dataset — real recordings, audited before modelling")
cards = [
    ("4,841", "utterances of held-out-linked MSA words"),
    ("79 → 78", "speakers → speaker groups"),
    ("100", "distinct words"),
    ("14.2%", "mispronounced labels (686 / 4,155)"),
]
for i, (n, lab) in enumerate(cards):
    card(s, 0.55 + i * 3.11, 1.45, 2.95, 1.25, n, lab,
         num_color=(TEAL if i != 3 else GOLD))
bullets(s, 0.55, 3.0, 7.5, 2.9, [
    "16 kHz mono WAV, 0.90 h total, median clip 0.63 s — 0 unreadable or missing files after audit",
    "Working corpus: MON3EMPASHA/arabic_mispronunciation_dataset (open access, no gate)",
    "Original target corpus L2-KSU (gated, CC BY-NC-ND) returned 403 — kept as the licensed next step",
    "Audited by the data owner (Member A): counts, duration, sample rates, per-contrast error support",
], size=15.5, gap=7)
callout(s, 8.35, 3.15, 4.45, 1.9,
        "Licence of the working corpus is undeclared.\nUse: research prototype only — no published claim until a licensed, documented corpus (L2-KSU) is evaluated.",
        size=13, fill=PALE_GOLD, line=GOLD, bold=False)

# ================================================================ slide 5: integrity + split
s = add_slide()
title(s, "Integrity: 50 duplicated recordings were leaking across splits")
bullets(s, 0.55, 1.5, 6.6, 3.9, [
    "MD5 hash of every file: 50 byte-identical recordings shared by speaker_62 and speaker_64",
    "All 50 pairs sat in different splits → the same audio appeared in train and test",
    "Fix: treat both speaker ids as one group → 79 ids become 78 groups; the split is built on groups",
    "One 0-byte clip removed (4,842 → 4,841); the split step now refuses to run if duplicates cross speaker ids",
    "QA gate on the frozen split: 19 checks, 0 failed",
], size=15.5, gap=7)
table(s, [
    ["Split", "Groups", "Utterances", "Mispronounced", "Positive rate"],
    ["train", "47", "2,957", "404", "0.137"],
    ["val", "14", "984", "136", "0.138"],
    ["test", "17", "900", "146", "0.162"],
], 7.55, 1.55, 5.25, col_widths=[1.0, 0.95, 1.25, 1.35, 1.2],
    font_size=13, row_h=0.44, aligns=["l", "c", "r", "r", "r"], first_col_bold=True)
tf = textbox(s, 7.55, 3.75, 5.25, 1.5)
fmt(tf.paragraphs[0], "sha256  4fddfab7…", size=17, color=NAVY, bold=True, space_after=2)
fmt(tf.add_paragraph(), "seed 42 · 60 / 20 / 20 · re-running reproduces the same hash",
    size=12.5, color=GREY, space_after=0)
callout(s, 0.55, 5.6, 12.25, 0.8,
        "The test speaker groups were never used for any choice — evaluated once, after everything was frozen",
        size=15)

# ================================================================ slide 6: label audit & ceiling (key)
s = add_slide()
title(s, "Key finding: labels are word-level — and noisy")
tf = textbox(s, 0.55, 1.45, 6.3, 0.32)
fmt(tf.paragraphs[0], "30 clips labelled “mispronounced” — listened to manually (Member A)", size=13.5, color=GREY, bold=True)
table(s, [
    ["Where the error was", "n", "share"],
    ["on the target letter", "5", "17%"],
    ["on another letter", "13", "43%"],
    ["clip sounds correct", "8", "27%"],
    ["unsure", "4", "13%"],
], 0.55, 1.9, 5.9, col_widths=[3.3, 0.8, 1.1], font_size=14, row_h=0.44,
    aligns=["l", "c", "r"])
tf = textbox(s, 0.55, 4.2, 5.9, 0.3)
fmt(tf.paragraphs[0], "Reverse check — 20 clips labelled “correct”: 70% correct (87.5% excluding unsure)",
    size=13, color=GREY, bold=True, space_after=0)
tf = textbox(s, 0.55, 4.65, 5.9, 0.30)
fmt(tf.paragraphs[0], "The noise is asymmetric: the corpus over-marks errors.", size=14, color=INK, italic=True, space_after=0)
callout(s, 6.85, 1.5, 5.95, 1.5,
        "label precision (positive class) ≈ 0.60 – 0.73\n→ F1 ceiling ≈ 0.75 – 0.80",
        size=18, fill=PALE_GOLD, line=GOLD)
bullets(s, 6.95, 3.25, 5.85, 2.6, [
    "Unit of prediction = the WORD; the target letter is guidance, not a diagnosis",
    "The ceiling is quoted next to every reported metric",
    "Failure analysis is read through this: most misses are words whose target letter is fine",
], size=15, gap=8)

# ================================================================ slide 7: pipeline
s = add_slide()
title(s, "System: one pipeline for evaluation and the demo")
steps = [
    ("1", "Preprocess", "mono · 16 kHz\nsilence trim\n6 s cap · peak normalise"),
    ("2", "Recognise", "frozen wav2vec2 Arabic\nphoneme ASR · CPU\nbatch size 1"),
    ("3", "Align", "greedy CTC decode\n+ consonant-only\nLevenshtein alignment"),
    ("4", "Features", "16 posterior, confidence\nand alignment features\nof the target consonant"),
    ("5", "Decide", "calibrated classifier\nper contrast · validation\nthreshold · abstention"),
]
W = 2.18
for i, (num, head, desc) in enumerate(steps):
    x = 0.55 + i * (W + 0.26)
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.55),
                             Inches(W), Inches(0.72))
    shp.adjustments[0] = 0.12
    shp.fill.solid()
    shp.fill.fore_color.rgb = NAVY
    shp.line.fill.background()
    shp.shadow.inherit = False
    p = shp.text_frame.paragraphs[0]
    shp.text_frame.margin_left = Inches(0.05)
    shp.text_frame.margin_right = Inches(0.05)
    fmt(p, f"{num}   {head}", size=14.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER, space_after=0)
    tfd = textbox(s, x + 0.05, 2.42, W - 0.1, 1.35)
    for k, line in enumerate(desc.split("\n")):
        p = tfd.paragraphs[0] if k == 0 else tfd.add_paragraph()
        fmt(p, line, size=11.5, color=INK, align=PP_ALIGN.CENTER, space_after=1)
    if i < 4:
        at = textbox(s, x + W + 0.02, 1.68, 0.22, 0.45)
        fmt(at.paragraphs[0], "→", size=18, bold=True, color=TEAL, align=PP_ALIGN.CENTER, space_after=0)
bullets(s, 0.55, 4.15, 12.25, 2.3, [
    "Same functions for evaluation and the web app — the demo imports the evaluator’s preprocessing and pipeline",
    "Recogniser frozen: MostafaMaroof/wav2vec2-arabic-phoneme-asr, revision 9c2bc0bc, float32 on CPU",
    "Baseline (the comparison): flag the word when the decoded phones substitute or delete the target consonant; score 1 − p_correct",
    "No metadata and no label-derived feature enters the classifier; scalers are fitted on train only",
], size=15, gap=7)

# ================================================================ slide 8: baseline + features
s = add_slide()
title(s, "Baseline rule and the 16 features")
tf = textbox(s, 0.55, 1.45, 5.6, 0.32)
fmt(tf.paragraphs[0], "Baseline — no learning, the fixed comparison point", size=13.5, color=TEAL, bold=True)
bullets(s, 0.55, 1.85, 5.75, 2.6, [
    "Flag the word if greedy CTC decoding substitutes or deletes the target consonant",
    "Ranking score: 1 − p_correct (an uncalibrated confidence proxy)",
    "Reports macro-F1, precision/recall, false-rejection rate, PER as diagnostic",
], size=14.5, gap=7)
tf = textbox(s, 0.55, 4.35, 5.75, 0.32)
fmt(tf.paragraphs[0], "Why calibration can help", size=13.5, color=TEAL, bold=True)
bullets(s, 0.55, 4.75, 5.75, 1.8, [
    "The argmax decision throws away margins, entropy, duration and alignment quality",
    "A small fitted classifier combines 16 weak signals into one calibrated probability",
    "A validation threshold trades false rejections against misses; an abstention band answers “uncertain, retry”",
], size=13.5, gap=5)
table(s, [
    ["Group", "Features"],
    ["Posteriors", "p_correct · p_competitor · margin · ratio"],
    ["Confidence", "entropy · max confidence · neighbour confidence"],
    ["Alignment", "align_ok · deletions · insertions · substitutions · target frames · relative position"],
    ["Acoustics", "clip duration · clip frames · energy"],
], 6.55, 1.5, 6.25, col_widths=[1.15, 5.1], font_size=12.5, row_h=0.62,
    first_col_bold=True)
callout(s, 6.55, 4.85, 6.25, 1.35,
        "16 features per (utterance, contrast) pair.\nOne row per utterance for the word-level decision.",
        size=13.5, fill=PALE_TEAL, line=TEAL, bold=False)

# ================================================================ slide 9: model selection
s = add_slide()
title(s, "Model selection on validation — threshold-free")
bullets(s, 0.55, 1.5, 12.25, 1.9, [
    "34 configurations per contrast: Logistic Regression (C 0.001 – 100) against a small MLP (layers (32)/(64)/(64,32), α 0.001–0.1, lr 0.0003–0.003, early stopping)",
    "Selection by validation average precision — it does not depend on a threshold, because thresholds are tuned afterwards; the MLP must beat the best LR by ≥ 0.01 AP",
    "Change logged before the test set was opened: an earlier selection by macro-F1 at a fixed 0.5 had picked a weaker S model",
], size=15, gap=7)
table(s, [
    ["Contrast", "Chosen model", "Val AP  (LR → chosen)", "Threshold", "Abstention band"],
    ["H   ح / هـ", "MLP hidden (64), α 0.001, lr 0.003, epoch 9", "0.389 → 0.508", "0.72", "± 0.03"],
    ["S   ص / س", "Logistic Regression, C = 0.01", "0.322 → 0.322", "0.62", "0 (none)"],
], 0.55, 3.35, 12.25, col_widths=[1.35, 4.6, 2.55, 1.45, 1.55], font_size=14.5,
    row_h=0.5, aligns=["l", "l", "c", "c", "c"], first_col_bold=True)
tf = textbox(s, 0.55, 5.15, 12.25, 1.4)
fmt(tf.paragraphs[0],
    "Threshold = argmax of validation macro-F1.  Abstention band = the one maximising validation macro-F1 on answered rows at ≥ 85% coverage; "
    "inside the band the app answers “uncertain — try again”.  For S, abstaining did not help on validation, so the band is zero.",
    size=12.5, color=GREY, space_after=0, line_spacing=1.05)

# ================================================================ slide 10: curves
s = add_slide()
title(s, "Training and validation curves")
picture(s, CURVES / "H_loss_curve.png", 0.55, 1.35, 7.1, 2.55)
picture(s, CURVES / "H_f1_curve.png", 8.0, 1.35, 2.3, 1.95)
picture(s, CURVES / "S_f1_curve.png", 10.45, 1.35, 2.35, 1.95)
tf = textbox(s, 0.6, 3.92, 7.0, 0.55)
fmt(tf.paragraphs[0], "H: MLP log-loss per epoch (stop at 9) and logistic regression loss per L-BFGS iteration",
    size=10.5, color=GREY, space_after=0)
tf = textbox(s, 8.0, 3.32, 2.3, 1.1)
fmt(tf.paragraphs[0], "H validation score per MLP epoch (AP peaks at 9)", size=10.5, color=GREY, space_after=0, align=PP_ALIGN.CENTER)
tf = textbox(s, 10.45, 3.32, 2.35, 1.1)
fmt(tf.paragraphs[0], "S validation AP highest after the first epoch — LR wins", size=10.5, color=GREY, space_after=0, align=PP_ALIGN.CENTER)
picture(s, CURVES / "H_learning_curve.png", 0.55, 4.45, 3.0, 2.25)
picture(s, CURVES / "S_learning_curve.png", 3.7, 4.45, 3.0, 2.25)
tf = textbox(s, 0.55, 6.72, 6.2, 0.3)
fmt(tf.paragraphs[0], "Learning curves: validation AP vs share of training speaker groups (3 seeds)", size=10.5, color=GREY, space_after=0)
bullets(s, 7.0, 4.45, 5.8, 2.45, [
    "Learning curves are still rising at 100% — more training speakers would help",
    "Validation was optimistic: H macro-F1 0.517 → 0.753 on validation, but 0.485 → 0.513 on test",
    "Selection used AP, so macro-F1 at a fixed 0.5 is not the stopping signal",
], size=13, gap=6)

# ================================================================ slide 11: results
s = add_slide()
title(s, "Result on the held-out test set (evaluated once)")
table(s, [
    ["Unit", "n", "Errors", "Baseline macro-F1", "Calibrated macro-F1", "Δ (points)", "95% CI of Δ"],
    ["H   ح / هـ", "137", "26", "0.485", "0.513", "+2.8", "−7.1 … +11.1"],
    ["S   ص / س", "186", "21", "0.374", "0.492", "+11.9", "+4.6 … +18.6"],
    ["Mean of H and S  (primary)", "—", "—", "0.429", "0.503", "+7.3", "—"],
    ["Word  (one row per recording)", "292", "42", "0.420", "0.503", "+8.4", "+2.4 … +13.6"],
], 0.55, 1.5, 12.25, col_widths=[3.15, 0.75, 0.9, 1.75, 1.9, 1.15, 1.9], font_size=15,
    row_h=0.58, aligns=["l", "c", "c", "c", "c", "c", "c"], first_col_bold=True, header_size=13)
callout(s, 0.55, 4.75, 12.25, 0.9,
        "Qualified yes — word-level interval excludes zero  ·  H alone is within noise  ·  2.2% of rows answered “uncertain”",
        size=16)
tf = textbox(s, 0.55, 5.8, 12.25, 1.0)
fmt(tf.paragraphs[0],
    "95% CI from a 1,000-resample bootstrap over speaker groups. A word is flagged if any of its contrast rows is flagged. "
    "7 of 323 rows were answered uncertain. Test = 17 speaker groups never seen in training or selection.",
    size=12, color=GREY, space_after=0, line_spacing=1.05)

# ================================================================ slide 12: what the gain means
s = add_slide()
title(s, "What the gain means: a conservative tutor, not a sensitive detector")
table(s, [
    ["Word level (test)", "Baseline", "Calibrated"],
    ["False-rejection rate", "0.540", "0.180"],
    ["Error recall", "0.571", "0.190"],
    ["Error precision", "0.151", "0.151"],
    ["Error-class F1", "0.239", "0.168"],
], 0.55, 1.5, 5.9, col_widths=[3.0, 1.4, 1.4], font_size=14.5, row_h=0.44,
    aligns=["l", "c", "c"], first_col_bold=True)
tf = textbox(s, 0.55, 3.85, 5.9, 0.32)
fmt(tf.paragraphs[0], "Word-level confusion matrices  [correct kept, correct flagged] / [missed, caught]", size=12, color=GREY, bold=True)
table(s, [
    ["", "Baseline", "Calibrated"],
    ["correct", "115 / 135", "205 / 45"],
    ["mispronounced", "18 / 24", "34 / 8"],
], 0.55, 4.25, 5.9, col_widths=[1.6, 1.8, 1.8], font_size=14, row_h=0.44,
    aligns=["l", "c", "c"], first_col_bold=True)
bullets(s, 6.95, 1.55, 5.85, 4.6, [
    "The macro-F1 gain comes from the correct class: correct words wrongly flagged drop from 54% to 18%",
    "The price: the share of real errors caught drops from 57% to 19%",
    "Error-class F1 falls on both contrasts — macro-F1 rises anyway because the classes are averaged equally",
    "For a beginner, being told “wrong” half the time on a correct word is the worse failure — so this is a conservative tutor",
    "Both sides are reported; the abstention band is small (2.2%)",
], size=14.5, gap=7)

# ================================================================ slide 13: failure analysis
s = add_slide()
title(s, "Failure analysis: the 20 most confident test errors")
bullets(s, 0.55, 1.5, 6.4, 4.9, [
    "19 of the 20 are missed errors; 1 is a false rejection — consistent with the class behaviour",
    "Categories from the features (not from listening):",
    ("16 — recogniser heard the target as correct: p_correct high, competitor near 0   (e.g. لحظة, p_correct = 0.997)", 1),
    ("2 — low-confidence acoustic evidence   (e.g. الحياة, p_correct = 0.000 yet p(mis) = 0.121)", 1),
    ("2 — alignment failed to place the target   (e.g. الهاتف labelled correct, flagged at 0.991)", 1),
    "The dominant pattern matches the label audit: when the corpus marks a word mispronounced, the error is usually NOT on the target letter — so a model built on target-consonant evidence correctly hears a good ح and misses the word’s real error",
], size=14.5, gap=7)
callout(s, 7.35, 1.6, 5.45, 2.6,
        "Still open: listen to these 20 clips to separate\n"
        "· label noise (27% of audited positives sounded correct),\n"
        "· recogniser smoothing (a learner sound normalised toward the expected phoneme),\n"
        "· a real target-consonant error the model missed.",
        size=13, fill=PALE_GOLD, line=GOLD, bold=False)
bullets(s, 7.35, 4.45, 5.45, 2.0, [
    "The categories are hypotheses from feature values — not verdicts",
    "The full 20-case list: member_c/failure_analysis_words.md",
], size=13.5, gap=7)

# ================================================================ slide 14: working system
s = add_slide()
title(s, "The working system: one-page web app in Docker")
picture(s, SHOT, 0.55, 1.35, 3.4, 5.4)
bullets(s, 4.35, 1.45, 8.45, 5.4, [
    "16 practice prompts (8 per contrast); the target letter is highlighted inside the word",
    "One tap records — it stops on its own after 4 s — or upload a file; the result appears immediately: correct / needs practice / uncertain, a probability gauge and one English articulation tip",
    "Wording follows the label unit: “The word was likely mispronounced. Start with the highlighted sound” — never “your ح was wrong”",
    "Live-recording guards: silence trim (padded mic takes: macro-F1 0.675 → 0.249 → 0.624) and a word check that rejects 98–99% of other words",
    "Latency on CPU: mean 280 ms, p95 470 ms per word  ·  recordings are deleted right after scoring",
    "Integration: all 323 test rows through the demo → 0 decision mismatches (identical inside the Docker image)",
    "Docker: offline image, loads in ~5 s; app.py + web/ on the same member_d/pipeline.py as the evaluation",
], size=14, gap=6)

# ================================================================ slide 15: limitations
s = add_slide()
title(s, "Limitations and ethics")
bullets(s, 0.55, 1.5, 6.05, 5.1, [
    "Corpus licence undeclared; speaker ages and L1 undocumented → research prototype, no published claim until a licensed corpus (L2-KSU) is run through the same pipeline",
    "Word-level labels: the system cannot say which sound was wrong — the letter is guidance",
    "Small test set: 42 mispronounced words (26 H, 21 S) — differences of a few points are noise",
    "The baseline is a fixed, untuned rule — a tuned-threshold baseline is the next control",
], size=15, gap=9)
bullets(s, 6.85, 1.5, 5.95, 5.1, [
    "Live-recording guards were fitted on corpus clips; behaviour on new learners is not yet measured",
    "Recogniser errors can look like learner errors (abstention and cautious wording reduce, not remove, misleading feedback)",
    "No new recordings were collected; no audio, features or model weights are in the repository or the image",
    "Only the two small fitted classifiers and per-recording scores are committed — same exposure as the frozen split",
], size=15, gap=9)

# ================================================================ slide 16: conclusion
s = add_slide()
title(s, "Conclusion and next steps")
callout(s, 0.55, 1.45, 12.25, 1.35,
        "A frozen phoneme recogniser + a 16-feature calibrated classifier improves word-level macro-F1 on unseen speakers by +8.4 points — "
        "a conservative tutor: false rejections 54% → 18%, error recall 57% → 19%. The web app reproduces the evaluated decisions in ~0.3 s per word on CPU.",
        size=15, fill=PALE_TEAL, line=TEAL)
bullets(s, 0.55, 3.05, 6.0, 3.3, [
    "1 — Add a tuned-threshold baseline on validation (separate feature value from threshold value)",
    "2 — Listen to the 20 failure clips and the abstained rows",
    "3 — Run the same pipeline on L2-KSU — phoneme-level annotations for the original phoneme-level question",
    "4 — Add training speakers: the learning curves are still rising at 100%",
], size=15, gap=9)
tf = textbox(s, 6.9, 3.05, 5.9, 3.3)
fmt(tf.paragraphs[0], "Reproducible by design", size=16, color=TEAL, bold=True, space_after=8)
fmt(tf.add_paragraph(), "runs/final/TEST_EVALUATED.json — the test split was evaluated once; the training script refuses to overwrite runs/final",
    size=13, color=INK, space_after=6)
fmt(tf.add_paragraph(), "Frozen split: sha256 4fddfab7…  ·  19 QA checks pass", size=13, color=INK, space_after=6)
fmt(tf.add_paragraph(), "run_all.sh / run_all.ps1 rebuild everything; Docker image verified offline", size=13, color=INK, space_after=10)
fmt(tf.add_paragraph(), "Questions?", size=22, color=NAVY, bold=True, space_after=0)

# ------------------------------------------------------------------ footers
total = len(prs.slides._sldIdLst)
for i, slide in enumerate(prs.slides, start=1):
    if i == 1:
        continue
    footer(slide, i, total)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"[ok] wrote {OUT}  ({OUT.stat().st_size / 1024:.0f} KB, {total} slides)")
