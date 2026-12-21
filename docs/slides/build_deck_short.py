"""
Concise 10-slide deck: ideas, models and result first, fewer numbers.

Run from the repository root:
    python docs/slides/build_deck_short.py
    -> docs/slides/FushaCoach_Mini_10slides.pptx
"""

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "FushaCoach_Mini_10slides.pptx"
SHOT = ROOT / "docs" / "report" / "figures" / "app_screenshot.png"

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


def add_slide():
    return prs.slides.add_slide(BLANK)


def textbox(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    return tf


def fmt(p, text, size=17, color=INK, bold=False, italic=False, space_after=5,
        align=PP_ALIGN.LEFT, line_spacing=1.0):
    p.text = ""
    p.alignment = align
    p.line_spacing = line_spacing
    p.space_after = Pt(space_after)
    r = p.add_run()
    r.text = text
    f = r.font
    f.name = FONT
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color
    return p


def title(slide, text):
    tf = textbox(slide, 0.55, 0.32, 12.25, 0.72, anchor=MSO_ANCHOR.MIDDLE)
    fmt(tf.paragraphs[0], text, size=26, color=NAVY, bold=True, space_after=0)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.06),
                                 Inches(1.5), Inches(0.055))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()


def bullets(slide, x, y, w, h, items, size=17, color=INK, gap=8, line_spacing=1.05):
    """items: str, or (str, level), or (str, level, color)."""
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
            prefix, sz = "\u25AA  ", size
        else:
            prefix, sz = "      \u2013  ", size - 2
        fmt(p, prefix + text, size=sz, color=col, space_after=gap, line_spacing=line_spacing)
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
    fmt(tf.paragraphs[0], number, size=26, bold=True, color=num_color,
        align=PP_ALIGN.CENTER, space_after=1)
    fmt(tf.add_paragraph(), label, size=11.5, color=GREY, align=PP_ALIGN.CENTER,
        space_after=0, line_spacing=0.95)


def callout(slide, x, y, w, h, text, size=17, fill=PALE_TEAL, line=TEAL,
            color=NAVY, bold=True, italic=False):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
    shp.adjustments[0] = 0.07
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
    first = True
    for line_text in text.split("\n"):
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        fmt(p, line_text, size=size, bold=bold, italic=italic, color=color,
            align=PP_ALIGN.CENTER, space_after=0, line_spacing=1.0)


def table(slide, rows, x, y, w, col_widths=None, font_size=14, row_h=0.46,
          aligns=None, header=True, first_col_bold=True):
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
            cell.margin_left = cell.margin_right = Inches(0.10)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            is_head = header and i == 0
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if is_head else (
                RGBColor(0xF6, 0xF8, 0xFB) if i % 2 == 0 else WHITE)
            al = PP_ALIGN.LEFT
            if aligns and aligns[j] == "c":
                al = PP_ALIGN.CENTER
            elif aligns and aligns[j] == "r":
                al = PP_ALIGN.RIGHT
            fmt(cell.text_frame.paragraphs[0], str(rows[i][j]),
                size=font_size, bold=is_head or (first_col_bold and j == 0),
                color=WHITE if is_head else INK, align=al, space_after=0)
    return shape


def picture(slide, path, x, y, w, h):
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    left = x + (w - pw) / 2
    top = y + (h - ph) / 2
    pic = slide.shapes.add_picture(str(path), Emu(int(Inches(left))),
                                   Emu(int(Inches(top))), Emu(int(Inches(pw))),
                                   Emu(int(Inches(ph))))
    pic.line.color.rgb = LINE
    pic.line.width = Pt(0.75)
    return pic


def footer(slide, i, total):
    tf = textbox(slide, 0.55, 7.1, 9.0, 0.26)
    fmt(tf.paragraphs[0],
        "FushaCoach Mini  ·  Speech Recognition  ·  Zewail City of Science, Technology and Innovation",
        size=9.5, color=GREY, space_after=0)
    nf = textbox(slide, 11.9, 7.1, 0.9, 0.26)
    fmt(nf.paragraphs[0], f"{i} / {total}", size=9.5, color=GREY,
        align=PP_ALIGN.RIGHT, space_after=0)


# ---------------------------------------------------------------- 1. title
s = add_slide()
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
acc = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(2.5), Inches(1.6), Inches(0.07))
acc.fill.solid()
acc.fill.fore_color.rgb = TEAL
acc.line.fill.background()

tf = textbox(s, 0.85, 2.75, 11.6, 1.0)
fmt(tf.paragraphs[0], "FushaCoach Mini", size=54, color=WHITE, bold=True, space_after=0)
tf = textbox(s, 0.85, 3.8, 11.4, 0.9)
fmt(tf.paragraphs[0],
    "Pronunciation feedback for non-native learners of Modern Standard Arabic",
    size=21, color=RGBColor(0xCF, 0xE3, 0xE2), space_after=0)
tf = textbox(s, 0.85, 5.35, 11.6, 1.4)
fmt(tf.paragraphs[0], "Speech Recognition — Course Project  ·  Zewail City of Science, Technology and Innovation",
    size=13, color=RGBColor(0xA9, 0xBC, 0xCB), space_after=6)
fmt(tf.add_paragraph(),
    "Mariam Samir (202200562)   ·   Aya Selim Elgendy (202202258)   ·   "
    "Karim Wael (202202212)   ·   Moamen Elsayed Elsharkawy (202202015)",
    size=13, color=RGBColor(0xA9, 0xBC, 0xCB), space_after=6)
fmt(tf.add_paragraph(), "December 2026", size=12, color=RGBColor(0x7F, 0x96, 0xA9), space_after=0)

# ---------------------------------------------------------------- 2. problem
s = add_slide()
title(s, "A right word can hide a wrong sound")
bullets(s, 0.55, 1.55, 7.4, 3.6, [
    "Speech recognition returns text — not whether the word was pronounced correctly.",
    "A learner says \u201cهَليب\u201d instead of \u201cحَليب\u201d: the transcript looks fine, the consonant is wrong.",
    "We target two contrasts that are hard for beginners:",
    ("ح /ħ/ — a deep throat constriction   versus   هـ /h/ — a light breath", 1),
    ("ص /sˤ/ — emphatic, dark, backed   versus   س /s/ — plain, front sibilant", 1),
    "The learner needs one useful judgement on one word — not a language lecture.",
], size=16.5, gap=9)
card(s, 8.35, 1.55, 4.45, 1.35, "ح  /  هـ", "the throat pair", num_color=TEAL)
card(s, 8.35, 3.05, 4.45, 1.35, "ص  /  س", "the emphasis pair", num_color=TEAL)
callout(s, 0.55, 5.6, 12.25, 0.85,
        "The text can be right while the sound is wrong.", size=17, fill=PALE_TEAL, line=TEAL)

# ---------------------------------------------------------------- 3. goal
s = add_slide()
title(s, "Goal: one clear, honest judgement per word")
callout(s, 0.55, 1.5, 12.25, 1.25,
        "Given a prompted word and a recording  →  correct  ·  needs practice  ·  uncertain — please retry\n"
        "+  one short English tip on how to shape the target sound",
        size=18, fill=PALE_TEAL, line=TEAL)
bullets(s, 0.55, 3.05, 12.25, 3.3, [
    "Judge the word — the target letter is highlighted as guidance, never as a claim that this letter is the problem.",
    "Abstain when unsure: \u201cuncertain — try again\u201d is better than confident wrong feedback.",
    "One page in the browser, one tap to record; about 0.3 seconds per word on a normal CPU.",
    "Research prototype, not a certified assessment: the corpus declares no licence and word labels are noisy.",
], size=17, gap=12)

# ---------------------------------------------------------------- 4. system + models
s = add_slide()
title(s, "How it works: a frozen listener and a small coach")
steps = [
    ("1", "Preprocess", "16 kHz mono\nsilence trim\nnormalise"),
    ("2", "Recognise", "frozen phoneme ASR\nwav2vec2\nMostafaMaroof / ...ar-phoneme-asr"),
    ("3", "Align", "greedy CTC decode\n+ consonant edit\nalignment to the prompt"),
    ("4", "Features", "16 signals of the\ntarget consonant:\nposterior, margin, alignment"),
    ("5", "Decide", "our classifier\n+ validation threshold\n+ abstention band"),
]
W = 2.18
for i, (num, head, desc) in enumerate(steps):
    x = 0.55 + i * (W + 0.26)
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.5),
                             Inches(W), Inches(0.68))
    shp.adjustments[0] = 0.12
    shp.fill.solid()
    shp.fill.fore_color.rgb = NAVY
    shp.line.fill.background()
    shp.shadow.inherit = False
    shp.text_frame.margin_left = Inches(0.04)
    shp.text_frame.margin_right = Inches(0.04)
    fmt(shp.text_frame.paragraphs[0], f"{num}   {head}", size=14.5, bold=True,
        color=WHITE, align=PP_ALIGN.CENTER, space_after=0)
    tfd = textbox(s, x + 0.04, 2.3, W - 0.08, 1.5)
    for k, line in enumerate(desc.split("\n")):
        p = tfd.paragraphs[0] if k == 0 else tfd.add_paragraph()
        fmt(p, line, size=11, color=INK, align=PP_ALIGN.CENTER, space_after=1)
    if i < 4:
        at = textbox(s, x + W + 0.01, 1.62, 0.24, 0.45)
        fmt(at.paragraphs[0], "→", size=18, bold=True, color=TEAL, align=PP_ALIGN.CENTER, space_after=0)

tf = textbox(s, 0.55, 4.0, 6.0, 0.35)
fmt(tf.paragraphs[0], "The two models in this project", size=14, bold=True, color=TEAL, space_after=0)
table(s, [
    ["Role", "Model", "What it does"],
    ["Listener (frozen)", "MostafaMaroof / wav2vec2-arabic-phoneme-asr",
     "gives phoneme probabilities per frame"],
    ["Our coach (trained)", "MLP (64) for ح/هـ  ·  Logistic Regression for ص/س",
     "turns 16 signals into a decision"],
    ["Baseline (no learning)", "Rule: decoded target consonant changed or missing",
     "the comparison point"],
], 0.55, 4.4, 12.25, col_widths=[2.2, 5.0, 5.0], font_size=12.5, row_h=0.5,
    aligns=["l", "l", "l"])
tf = textbox(s, 0.55, 6.6, 12.25, 0.35)
fmt(tf.paragraphs[0],
    "The listener stays frozen — 0.9 h of audio would overfit, and the improvement must come from our layer.",
    size=12, color=GREY, italic=True, space_after=0)

# ---------------------------------------------------------------- 5. data + findings
s = add_slide()
title(s, "Data first: what we audited before training")
tf = textbox(s, 0.55, 1.45, 6.0, 0.3)
fmt(tf.paragraphs[0], "The corpus", size=14, bold=True, color=TEAL, space_after=0)
bullets(s, 0.55, 1.85, 5.9, 2.6, [
    "4,841 real recordings · 100 words · 79 speakers → 78 speaker groups",
    "Open Arabic mispronunciation dataset (MON3EMPASHA), 16 kHz mono, 0.9 h",
    "The original target corpus L2-KSU is gated (CC BY-NC-ND) — reserved for the licensed next step",
], size=15, gap=9)
tf = textbox(s, 6.85, 1.45, 6.0, 0.3)
fmt(tf.paragraphs[0], "What the audit found", size=14, bold=True, color=GOLD, space_after=0)
bullets(s, 6.85, 1.85, 5.95, 3.1, [
    "50 duplicated recordings sat under two speaker ids — and would have leaked across train and test. Fixed: both ids became one group (split by group).",
    "Labels are word-level, not phoneme-level: only 17% of labelled errors are on the target letter; 27% of labelled errors sound correct.",
    "So the unit of prediction is the WORD, and the noise sets an F1 ceiling of about 0.75–0.80.",
    "No licence is declared on the corpus — research prototype only.",
], size=14.5, gap=8)
callout(s, 0.55, 5.6, 12.25, 0.85,
        "Audit first: two findings changed the project before a single model was trained.",
        size=16, fill=PALE_GOLD, line=GOLD)

# ---------------------------------------------------------------- 6. models
s = add_slide()
title(s, "Our model: small, interpretable, chosen on validation")
bullets(s, 0.55, 1.5, 6.35, 4.9, [
    "16 features per (word × contrast): probability of the expected phoneme, of its competitor, their margin and ratio, entropy, alignment success, length, energy, …",
    "Class weights balanced — errors are only 14% of the corpus",
    "Two families compared on validation: Logistic Regression versus a small MLP",
    "Selection metric: validation average precision — threshold-free, because the threshold is tuned afterwards",
    "MLP had to beat the best logistic regression by at least 0.01 AP; otherwise the simpler model wins",
], size=15, gap=9)
table(s, [
    ["Contrast", "Chosen model", "Threshold", "Uncertain band"],
    ["ح / هـ", "MLP, hidden 64, early stop at epoch 9", "0.72", "± 0.03"],
    ["ص / س", "Logistic Regression, C = 0.01", "0.62", "0"],
], 6.95, 1.55, 5.85, col_widths=[1.15, 3.0, 0.95, 1.05], font_size=12.5,
    row_h=0.62, aligns=["l", "l", "c", "c"])
callout(s, 6.95, 3.95, 5.85, 1.75,
        "34 configurations tested.\nOnly the two small fitted models are kept —\nno speech model is retrained.",
        size=13.5, fill=PALE_TEAL, line=TEAL, bold=False)
tf = textbox(s, 6.95, 5.9, 5.85, 0.6)
fmt(tf.paragraphs[0],
    "Every choice — model family, threshold, uncertain band — made on validation only.",
    size=12.5, color=GREY, italic=True, space_after=0)

# ---------------------------------------------------------------- 7. fairness
s = add_slide()
title(s, "How we make the score honest")
bullets(s, 0.55, 1.55, 6.35, 4.6, [
    "Split 60 / 20 / 20 by speaker group — test speakers are never seen while training or choosing",
    "Every decision made on validation; the test split is evaluated exactly once, after everything is frozen",
    "Frozen split fingerprint (sha256): any edit is detected; re-running gives the same split",
    "19 automatic checks: no speaker or group crosses splits, labels valid, enough errors in test",
], size=15.5, gap=10)
callout(s, 6.95, 1.55, 5.85, 1.15,
        "Split hash  4fddfab7…  ·  seed 42\nre-running reproduces the same hash",
        size=13.5, fill=PALE_TEAL, line=TEAL, bold=False)
callout(s, 6.95, 2.9, 5.85, 1.5,
        "We report the F1 ceiling (≈ 0.75–0.80)\nnext to every score —\nthe labels themselves disagree with a careful listener.",
        size=13.5, fill=PALE_GOLD, line=GOLD, bold=False)
tf = textbox(s, 6.95, 4.6, 5.85, 1.5)
fmt(tf.paragraphs[0], "Two sources of leakage we caught:", size=13.5, bold=True, color=TEAL, space_after=4)
fmt(tf.add_paragraph(), "· the same recording under two speaker ids (50 files)", size=13, color=INK, space_after=3)
fmt(tf.add_paragraph(), "· an empty (0-byte) clip in the corpus", size=13, color=INK, space_after=3)

# ---------------------------------------------------------------- 8. results
s = add_slide()
title(s, "Results: a clearer, more conservative coach")
table(s, [
    ["Word level (test)", "Baseline", "Our system"],
    ["Accuracy", "47.6%", "72.9%"],
    ["Macro-F1  (primary)", "0.42", "0.50   (+8.4 points; 95% CI +2.4 … +13.6)"],
    ["Correct words wrongly rejected", "54%", "18%"],
    ["Real errors caught", "57%", "19%"],
], 0.55, 1.5, 12.25, col_widths=[3.3, 1.9, 7.05], font_size=15, row_h=0.55,
    aligns=["l", "c", "l"])
callout(s, 0.55, 4.35, 6.0, 1.55,
        "The gain is real but one-sided:\nfar fewer false alarms on correct words,\nfewer real errors caught.\nA conservative tutor — good for beginners.",
        size=14, fill=PALE_TEAL, line=TEAL)
bullets(s, 6.85, 4.35, 5.95, 2.2, [
    "H (ح/هـ): +2.8 points — 95% CI crosses zero (within noise)",
    "S (ص/س): +11.9 points — 95% CI +4.6 … +18.6",
    "Against the 0.75–0.80 label-noise ceiling, 0.50 is an honest gain",
], size=14, gap=7)
tf = textbox(s, 0.55, 6.6, 12.25, 0.4)
fmt(tf.paragraphs[0],
    "Test: 292 target words, 42 errors, 17 unseen speaker groups. Abstained on 2.2% of test rows.",
    size=12, color=GREY, space_after=0)

# ---------------------------------------------------------------- 9. the app
s = add_slide()
title(s, "The working system: one page, one tap")
picture(s, SHOT, 0.55, 1.35, 3.4, 5.4)
bullets(s, 4.35, 1.45, 8.45, 5.4, [
    "16 prompts (8 per contrast); the target letter is highlighted in the word",
    "Tap once to record — it stops by itself after 4 s — or upload a file; the decision, its probability and one English tip appear at once",
    "Wording follows the word-level unit: \u201cThe word was likely mispronounced. Start with the highlighted sound\u201d — never \u201cyour ح was wrong\u201d",
    "Guards for live audio: trim silence; reject a recording that does not match the shown word",
    "CPU Docker image, offline; about 0.3 s per word; records are deleted right after scoring",
    "The app reproduces the evaluation exactly: 0 decision mismatches on all 323 test rows",
], size=15.5, gap=9)

# ---------------------------------------------------------------- 10. conclusion
s = add_slide()
title(s, "Conclusion: a real gain — honest about its limits")
callout(s, 0.55, 1.45, 12.25, 1.5,
        "Qualified yes.  The frozen wav2vec2 phoneme recogniser + our small calibrated layer answers better than the direct-decoding baseline "
        "on unseen speakers: accuracy 47.6% → 72.9%, macro-F1 0.42 → 0.50 at word level. It does so as a conservative tutor: "
        "correct words wrongly rejected 54% → 18%, real errors caught 57% → 19%.",
        size=14.5, fill=PALE_TEAL, line=TEAL)
bullets(s, 0.55, 3.25, 6.0, 3.4, [
    "What we would do next:",
    ("re-run the same pipeline on licensed L2-KSU with phoneme-level labels", 1),
    ("listen to the 20 most confident failures", 1),
    ("add more training speakers (learning curves still rising)", 1),
    ("add a tuned-threshold baseline as the next fair control", 1),
], size=14.5, gap=7)
tf = textbox(s, 6.95, 3.25, 5.85, 1.5)
fmt(tf.paragraphs[0], "Models used", size=14.5, bold=True, color=TEAL, space_after=6)
fmt(tf.add_paragraph(), "Speech: MostafaMaroof/wav2vec2-arabic-phoneme-asr (frozen)", size=13, color=INK, space_after=4)
fmt(tf.add_paragraph(), "Our model: MLP (64) for ح/هـ · Logistic Regression for ص/س", size=13, color=INK, space_after=4)
fmt(tf.add_paragraph(), "Baseline: direct-decoding rule", size=13, color=INK, space_after=4)
tf2 = textbox(s, 6.95, 5.25, 5.85, 1.2, anchor=MSO_ANCHOR.MIDDLE)
fmt(tf2.paragraphs[0], "Questions?", size=28, bold=True, color=NAVY, space_after=0)

# ---------------------------------------------------------------- footers
total = len(prs.slides._sldIdLst)
for i, slide in enumerate(prs.slides, start=1):
    if i > 1:
        footer(slide, i, total)

prs.save(OUT)
print(f"[ok] wrote {OUT} ({OUT.stat().st_size/1024:.0f} KB, {total} slides)")
