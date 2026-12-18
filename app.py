"""FushaCoach Mini - web app (Member D).

Run from the repo root:  python app.py   then open http://localhost:7860
A small FastAPI server: it serves the single-page interface in web/ and one JSON endpoint,
POST /api/check. Every decision comes from member_d.pipeline.FushaCoach, which imports Member B's
preprocessing/features and Member C's saved models and decision rule, so the app cannot drift
from the evaluated numbers (checked by member_d/integration_test.py and member_d/app_check.py). For live
recordings two guards from member_d/checks.py run first: silence trim and the word check.
"""
import csv
import html
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from member_b.phonemes import LEXICON, canonical
from member_d.pipeline import CONTRAST_INFO, FushaCoach

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
OUT = Path(os.getenv("FUSHA_OUT_DIR", "/out"))  # the grading runner mounts /out; one CSV row per check, no audio
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".oga", ".opus", ".mp3", ".m4a", ".mp4", ".aac", ".webm", ".weba"}

print("Loading the recogniser and the classifiers (once)...", flush=True)
COACH = FushaCoach(runs_dir=os.getenv("FUSHA_RUNS_DIR"), device=os.getenv("FUSHA_DEVICE", "cpu"))
print(f"Ready in {COACH.load_seconds:.1f} s", flush=True)
PROMPTS = COACH.prompts
PROMPT_IDS = set(PROMPTS["prompt_id"])
MODEL_LOCK = threading.Lock()  # one recording at a time, as in the latency measurement

# --------------------------------------------------------------------------- Arabic text helpers
ZWJ = "\u200d"  # zero-width joiner: keeps the joined letter shapes when the word is split into coloured spans
RIGHT_JOINING = set("اأإآٱدذرزوؤة")  # letters that never connect to the letter after them
ARABIC_RUN = re.compile(r"[\u0600-\u06FF]+")


def ar(text):
    """Arabic run isolated with the HTML <bdi> element so it cannot reorder the Latin text around it."""
    return f'<bdi dir="rtl" lang="ar">{html.escape(text)}</bdi>'


def isolate_arabic(text):
    """English text with every Arabic run isolated, so "is هـ. ح needs" keeps its order."""
    parts, last = [], 0
    for m in ARABIC_RUN.finditer(text):
        parts += [html.escape(text[last:m.start()]), ar(m.group())]
        last = m.end()
    parts.append(html.escape(text[last:]))
    return "".join(parts)


def highlight(word, target):
    """Mark every occurrence of the target letter. Browsers shape an Arabic word as one run and ignore a colour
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
        out.append(f'<span class="hl">{before}{html.escape(ch)}{after}</span>')
        if after:
            out.append(ZWJ)
    return "".join(out)


# --------------------------------------------------------------------------- response building
# pronunciation -> one Arabic spelling, to name the closest other word in the technical details
KNOWN_WORDS = {}
for _w in LEXICON:
    KNOWN_WORDS.setdefault(" ".join(canonical(_w)), _w)

DECISIONS = {
    "wrong_word": ("That did not sound like the word", "The recording did not match the word shown, so it was not scored. "
                                                       "Say only that word, close to the microphone, then try again."),
    "correct": ("Sounds good", "The word sounded acceptable. Move on to the next word, or record it again to confirm."),
    "needs_practice": ("Needs practice", "The word was likely mispronounced. Start with the highlighted sound: "
                                          "it is the one this word practises."),
    "uncertain": ("Not sure, try again", "The evidence is too close to the decision line to judge. "
                                          "Record again, clearly and a little slower."),
}


def friendly(error):
    """Turn a pipeline ValueError into a sentence for the learner (never echo file paths)."""
    msg = str(error)
    if msg.startswith("Silent audio"):
        return "We could not hear anything in that recording. Check that the right microphone is selected and try again."
    if msg.startswith("Invalid or empty audio"):
        return "That recording is empty or damaged. Please record again."
    if "audio format" in msg:
        return msg
    return "That recording could not be checked. Please record again, or upload a WAV file."


def envelope(audio, bins=400):
    """Min/max per bin of the preprocessed audio, for drawing the waveform in the browser."""
    a = np.asarray(audio, dtype=np.float32)
    bins = max(1, min(bins, len(a)))
    edges = np.linspace(0, len(a), bins + 1).astype(int)
    lo = [round(float(a[s:e].min()), 3) if e > s else 0.0 for s, e in zip(edges[:-1], edges[1:])]
    hi = [round(float(a[s:e].max()), 3) if e > s else 0.0 for s, e in zip(edges[:-1], edges[1:])]
    return {"min": lo, "max": hi}


def result_payload(res):
    title, message = DECISIONS[res["decision"]]
    found = res["features"]["align_ok"] == 1
    # CTC output is spiky (one or two 20 ms frames per phone), so the span is widened to 60 ms for visibility
    mid = (res["target_start_sec"] + res["target_end_sec"]) / 2
    half = max((res["target_end_sec"] - res["target_start_sec"]) / 2, 0.03)
    tm = res["timings"]
    wc = res.get("word_check") or {}
    word_check = None
    if wc:
        word_check = {"passed": wc["passed"], "score": round(wc["score"], 2),
                      "closest_other": KNOWN_WORDS.get(wc["closest_other"], wc["closest_other"]),
                      "closest_other_score": round(wc["closest_other_score"], 2)}
    return {
        "decision": res["decision"], "title": title, "message": message,
        "p_mis": res["p_mis"], "threshold": res["threshold"], "band": res["band"],
        "tip_html": isolate_arabic(res["tip_en"]), "target_letter": res["target_letter"],
        "target_found": found, "target_start": max(mid - half, 0.0), "target_end": mid + half,
        "duration": res["duration_sec"], "envelope": envelope(res["audio"]),
        "trimmed": bool(res.get("trimmed")), "word_check": word_check,
        "details": {
            "model": res["model"],
            "baseline": "mispronounced" if res["baseline_pred"] else "correct",
            "expected_phones": res["canonical"], "recognised_phones": res["decoded"] or "(nothing)",
            "p_correct": res["features"]["p_correct"], "p_competitor": res["features"]["p_competitor"],
            "latency_ms": {k: round(v * 1000, 1) for k, v in tm.items()},
        },
    }


# --------------------------------------------------------------------------- app
app = FastAPI(title="FushaCoach Mini", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/api/prompts")
def prompts():
    contrasts = [{"id": c, "letters": list(info["letters"]), "ipa": list(info["ipa"]),
                  "label_html": f'{ar(info["letters"][0])} / {ar(info["letters"][1])}',
                  "pair": f'{info["ipa"][0]} vs {info["ipa"][1]}'}
                 for c, info in CONTRAST_INFO.items()]
    items = [{"id": r.prompt_id, "word": r.arabic, "word_html": highlight(r.arabic, r.target_letter),
              "contrast": r.contrast, "target": r.target_letter, "target_html": ar(r.target_letter)}
             for r in PROMPTS.itertuples()]
    return {"contrasts": contrasts, "prompts": items}


def log_check(prompt_id, payload):
    """Append one line to /out/session_log.csv when /out exists. Never fails a request, never stores audio."""
    if not OUT.is_dir():
        return
    try:
        path = OUT / "session_log.csv"
        new = not path.exists()
        wc = payload.get("word_check") or {}
        row = [time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), prompt_id, payload["decision"],
               f'{payload["p_mis"]:.3f}', wc.get("passed", ""), payload["trimmed"], f'{payload["duration"]:.2f}',
               payload["details"]["latency_ms"].get("total", "")]
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["utc_time", "prompt_id", "decision", "p_mis", "word_check_passed", "silence_trimmed",
                            "duration_sec", "total_ms"])
            w.writerow(row)
    except OSError:
        pass


def error(status, message):
    return JSONResponse(status_code=status, content={"error": message})


@app.post("/api/check")
def check(prompt_id: str = Form(...), audio: UploadFile = File(...)):
    if prompt_id not in PROMPT_IDS:
        return error(400, "Unknown word. Reload the page and choose a word from the list.")
    data = audio.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        return error(413, "That file is larger than 10 MB. One word needs only a few seconds of audio.")
    if len(data) < 64:
        return error(422, "That recording is empty. Please record again.")
    suffix = Path(audio.filename or "").suffix.lower()
    suffix = suffix if suffix in AUDIO_SUFFIXES else ".bin"
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        tmp.write(data)
        tmp.close()
        with MODEL_LOCK:
            res = COACH.predict(tmp.name, prompt_id, guards=True)
        payload = result_payload(res)
        log_check(prompt_id, payload)
        return payload
    except ValueError as e:
        return error(422, friendly(e))
    except subprocess.CalledProcessError:
        return error(422, "That file could not be read as audio. Please upload a WAV, MP3, M4A or OGG recording.")
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return error(500, "That recording could not be checked. Please record again, or upload a WAV file.")
    finally:
        Path(tmp.name).unlink(missing_ok=True)  # recordings are never kept


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("FUSHA_HOST", os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")),
                port=int(os.getenv("FUSHA_PORT", os.getenv("GRADIO_SERVER_PORT", "7860"))), log_level="warning")
