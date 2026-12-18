"""FushaCoach Mini - single-page Gradio demo (Member D).

Run from the repo root:  python app.py   then open http://localhost:7860
Everything the demo decides comes from member_d.pipeline.FushaCoach, which imports
Member B's preprocessing/features and Member C's saved models and decision rule.
"""
import html
import os
import re
import sys
import traceback
import warnings

# Gradio 5.50 warns that css/theme move to launch() in 6.0; 5.50's launch() does not accept them yet
warnings.filterwarnings("ignore", message=r"The '(css|theme)' parameter in the Blocks constructor", category=DeprecationWarning)

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from member_d.pipeline import CONTRAST_INFO, FushaCoach

print("Loading the recogniser and the classifiers (once)...", flush=True)
COACH = FushaCoach(runs_dir=os.getenv("FUSHA_RUNS_DIR"), device=os.getenv("FUSHA_DEVICE", "cpu"))
print(f"Ready in {COACH.load_seconds:.1f} s", flush=True)

PROMPTS = COACH.prompts
# Plain-text labels: Latin text always sits between two Arabic runs, so the bidi algorithm keeps the order
CHOICES = [(f"{r.prompt_id}  ·  {r.arabic}  ·  target letter {r.target_letter}", r.prompt_id) for r in PROMPTS.itertuples()]


def ar(text):
    """Arabic run isolated with the HTML <bdi> element so it cannot reorder the Latin text around it."""
    return f'<bdi dir="rtl" lang="ar">{html.escape(text)}</bdi>'


ARABIC_RUN = re.compile(r"[\u0600-\u06FF]+")


def tip_html(text):
    """English tip with every Arabic run isolated, so "is هـ. ح needs" keeps its order."""
    parts, last = [], 0
    for m in ARABIC_RUN.finditer(text):
        parts += [html.escape(text[last:m.start()]), ar(m.group())]
        last = m.end()
    parts.append(html.escape(text[last:]))
    return f"<p><b>Tip:</b> {''.join(parts)}</p>"


DECISION_STYLE = {
    "waiting": ("Ready", "#1a73e8", "#e8f0fe", "Choose a word, record it, then press Check."),
    "correct": ("Correct", "#1b7f3b", "#e8f5ec", "The word sounded acceptable."),
    "needs_practice": ("Needs practice", "#b3261e", "#fdecea", "The word was likely mispronounced. Start with the highlighted sound: it is the one this word practises."),
    "uncertain": ("Uncertain - please retry", "#5f6368", "#f1f3f4",
                  "The evidence is too close to the decision line to judge. Record again, clearly and a little slower."),
}

CSS = """
.word {font-size: 64px; line-height: 1.4; text-align: center; font-family: 'Noto Naskh Arabic','Amiri','Traditional Arabic',serif;}
.card {border-radius: 12px; padding: 18px 20px; margin-top: 4px; color: #202124;}
.card h2 {margin: 0 0 6px 0;}
.card .muted {color: #5f6368;}
.muted {color: var(--body-text-color-subdued); font-size: 13px;}
"""


ZWJ = "\u200d"  # zero-width joiner: keeps the joined letter shapes when the word is split into coloured spans
RIGHT_JOINING = set("اأإآٱدذرزوؤة")  # letters that never connect to the letter after them
HL_STYLE = "color:#d93025;text-decoration:underline;text-decoration-thickness:3px"


def highlight(word, target):
    """Colour every occurrence of the target letter. Browsers shape an Arabic word as one run and ignore a colour
    set on a single letter inside it, so the word is cut into spans and ZWJ restores the joins at each cut."""
    out = []
    for i, ch in enumerate(word):
        if ch != target:
            out.append(html.escape(ch))
            continue
        prev = next((c for c in reversed(word[:i]) if c.isalpha()), None)
        nxt = next((c for c in word[i + 1:] if c.isalpha()), None)
        before = ZWJ if prev and prev not in RIGHT_JOINING and prev != "ء" else ""
        after = ZWJ if nxt and nxt != "ء" else ""
        if before:
            out.append(ZWJ)
        out.append(f'<span class="hl" style="{HL_STYLE}">{before}{html.escape(ch)}{after}</span>')
        if after:
            out.append(ZWJ)
    return "".join(out)


def word_html(prompt_id):
    r = PROMPTS.loc[PROMPTS["prompt_id"] == prompt_id].iloc[0]
    letters = highlight(r.arabic, r.target_letter)
    (l1, l2), (i1, i2) = CONTRAST_INFO[r.contrast]["letters"], CONTRAST_INFO[r.contrast]["ipa"]
    return (f'<div class="word" dir="rtl" lang="ar">{letters}</div>'
            f'<div class="muted" style="text-align:center">Say the word once. Focus sound: <b>{ar(r.target_letter)}</b>. '
            f'Contrast: {i1} {ar(l1)} versus {i2} {ar(l2)}</div>')


def result_html(decision, p_mis=None, threshold=None, message=None):
    title, fg, bg, text = DECISION_STYLE[decision]
    body = f'<div style="color:#202124">{html.escape(message or text)}</div>'
    prob = ""
    if p_mis is not None:
        prob = (f'<div style="margin-top:8px;color:#202124">Probability of mispronunciation: '
                f'<b style="color:#202124">{p_mis:.0%}</b> <span style="color:#5f6368">(decision line {threshold:.0%})</span></div>')
    return (f'<div class="card" style="background:{bg};border:2px solid {fg};color:#202124">'
            f'<h2 style="color:{fg}">{title}</h2>{body}{prob}</div>')


def waveform(res):
    a = res["audio"]
    t = np.arange(len(a)) / 16000
    fig, ax = plt.subplots(figsize=(8, 2.4))
    ax.plot(t, a, lw=0.6, color="#3c4043")
    # CTC output is spiky (one or two 20 ms frames per phone), so the span is widened to 60 ms for visibility
    mid = (res["target_start_sec"] + res["target_end_sec"]) / 2
    half = max((res["target_end_sec"] - res["target_start_sec"]) / 2, 0.03)
    found = res["features"]["align_ok"] == 1
    label = (f"where the recogniser placed {res['target_letter']}" if found
             else f"{res['target_letter']} not recognised: gap where it was expected")
    ax.axvspan(max(mid - half, 0), mid + half, color="#c5221f" if found else "#f29900", alpha=0.3)
    ax.set(xlabel="seconds", yticks=[], xlim=(0, max(t[-1], 0.1)))
    ax.set_title("Your recording. Shaded: " + label, fontsize=9, loc="left", color="#c5221f" if found else "#b06000")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def details_md(res):
    tm = res["timings"]
    f = res["features"]
    return "\n".join([
        f"- **Model:** {res['model']}, threshold {res['threshold']:.2f}, uncertain band ±{res['band']:.2f}",
        f"- **Direct-decoding baseline would say:** {'mispronounced' if res['baseline_pred'] else 'correct'}",
        f"- **Expected phones:** `{res['canonical']}`",
        f"- **Recognised phones:** `{res['decoded'] or '(nothing)'}`",
        f"- **Target posterior:** p(correct) = {f['p_correct']:.3f}, p(competitor) = {f['p_competitor']:.3f}",
        f"- **Latency:** preprocess {tm['preprocess']*1000:.0f} ms · recogniser {tm['inference']*1000:.0f} ms · "
        f"features {tm['features']*1000:.0f} ms · classifier {tm['classify']*1000:.1f} ms · total {tm['total']*1000:.0f} ms",
    ])


def check(audio_path, prompt_id):
    if not prompt_id:
        return result_html("waiting", message="Choose a word first."), "", None, ""
    if not audio_path:
        return result_html("waiting", message="Record the word with the microphone or upload a file, then press Check."), "", None, ""
    tip = PROMPTS.loc[PROMPTS["prompt_id"] == prompt_id, "tip_en"].iloc[0]
    try:
        res = COACH.predict(audio_path, prompt_id)
    except ValueError as e:
        return result_html("uncertain", message=f"{e} Please record again."), tip_html(tip), None, ""
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return result_html("uncertain", message="This recording could not be processed. Please record again."), tip_html(tip), None, ""
    fig = waveform(res)
    out = (result_html(res["decision"], res["p_mis"], res["threshold"]), tip_html(res["tip_en"]), fig, details_md(res))
    plt.close(fig)
    return out


def clear():
    return None, result_html("waiting"), "", None, ""


# delete_cache: uploaded and recorded files older than 10 minutes are removed every 10 minutes
with gr.Blocks(title="FushaCoach Mini", css=CSS, theme=gr.themes.Soft(), delete_cache=(600, 600)) as demo:
    gr.HTML(f"<h1>FushaCoach Mini</h1><p>Pronunciation feedback for learners of Modern Standard Arabic on two hard contrasts: "
            f"<b>{ar('ح')}</b> versus <b>{ar('هـ')}</b>, and <b>{ar('ص')}</b> versus <b>{ar('س')}</b>. "
            "Pick a word, say it, and get one judgement on the word, based mainly on the evidence for the highlighted sound.</p>")
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Dropdown(choices=CHOICES, value=CHOICES[0][1], label="1. Choose a word")
            word = gr.HTML(word_html(CHOICES[0][1]))
            audio = gr.Audio(sources=["microphone", "upload"], type="filepath", format="wav",
                             label="2. Record or upload (one word, 1-3 seconds)")
            with gr.Row():
                btn = gr.Button("3. Check pronunciation", variant="primary")
                again = gr.Button("Try again")
        with gr.Column(scale=1):
            result = gr.HTML(result_html("waiting"))
            tip = gr.HTML()
            plot = gr.Plot(label="Your recording (shaded = the focus sound)", show_label=False)
            with gr.Accordion("Details", open=False):
                details = gr.Markdown()
    gr.HTML('<div class="muted">Research prototype for the DSAI 456 Speech Recognition course. '
                "Frozen wav2vec2 phoneme recogniser + calibrated classifier, trained on a word corpus whose labels "
                "are word-level, so a judgement can be affected by other sounds in the word. Not a certified assessment. "
                "Recordings are used only to compute the feedback and are deleted from the server's temporary cache within about 10 minutes.</div>")

    prompt.change(word_html, prompt, word).then(clear, None, [audio, result, tip, plot, details])
    btn.click(check, [audio, prompt], [result, tip, plot, details], api_name="check")
    again.click(clear, None, [audio, result, tip, plot, details])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    )
