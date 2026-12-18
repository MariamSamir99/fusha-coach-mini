"""Member D - check the running web app end to end through its HTTP API.

Sends held-out recordings to POST /api/check exactly as the browser does.
- Recordings the word check lets through and the silence trim leaves untouched must get the same
  decision and probability as runs/final/preds.csv (within --tol): the guards add a step, they do
  not change the evaluated classifier.
- The same recordings sent with a different word must come back as "wrong_word".
- The error paths answer with a clear message.

    python -m member_d.app_check --url http://127.0.0.1:7860 --per-decision 3
Needs the corpus in data/raw (or --audio-dir) and runs/final/preds.csv. Standard library only.
"""
import argparse
import json
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def post(url, fields, file_name=None, file_bytes=None, timeout=120):
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    if file_name is not None:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="audio"; filename="{file_name}"\r\n'
                     f"Content-Type: application/octet-stream\r\n\r\n".encode() + file_bytes + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(url, data=b"".join(parts), method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    ap.add_argument("--preds", default=str(ROOT / "runs" / "final" / "preds.csv"))
    ap.add_argument("--audio-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--per-decision", type=int, default=3)
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    base = args.url.rstrip("/")

    with urllib.request.urlopen(base + "/api/prompts", timeout=30) as r:
        prompts = pd.DataFrame(json.loads(r.read())["prompts"])
    preds = pd.read_csv(args.preds, keep_default_na=False)
    rows = preds.merge(prompts, left_on=["text", "contrast"], right_on=["word", "contrast"])
    failures = 0
    picks = []
    for d in ("correct", "needs_practice", "uncertain"):
        # only 7 test rows are "uncertain" at all, so one comparable clip is enough there
        need = 1 if d == "uncertain" else args.per_decision
        found = 0
        for r in rows[rows.decision == d].head(40).itertuples():
            audio = Path(args.audio_dir) / r.audio_path
            status, body = post(base + "/api/check", {"prompt_id": r.id}, audio.name, audio.read_bytes())
            wc = body.get("word_check") or {}
            if status == 200 and (body.get("trimmed") or not wc.get("passed")):
                continue  # held back by a guard: not comparable with the evaluated run
            ok = status == 200 and body.get("decision") == r.decision and abs(body.get("p_mis", -1) - float(r.p_mis)) <= args.tol
            failures += not ok
            print(f"{r.id} {r.decision:<15} expected p={float(r.p_mis):.4f} | app {status} {body.get('decision')} "
                  f"p={body.get('p_mis', float('nan')):.4f} | {'OK' if ok else 'MISMATCH'}")
            picks.append(r)
            found += 1
            if found == need:
                break
        if found < need:
            failures += 1
            print(f"only {found} {d} clips passed the word check | NOT ENOUGH")
    picks = pd.DataFrame(picks)

    # the same recordings, sent while a different word is shown
    words = dict(zip(prompts.id, prompts.word))
    for k, r in enumerate(picks.head(6).itertuples()):
        others = [p for p in prompts.id if words[p] != r.text]
        other = others[(5 * k + 3) % len(others)]
        audio = Path(args.audio_dir) / r.audio_path
        status, body = post(base + "/api/check", {"prompt_id": other}, audio.name, audio.read_bytes())
        ok = status == 200 and body.get("decision") == "wrong_word"
        failures += not ok
        print(f"{r.id} clip sent as {other}: {status} {body.get('decision')} | {'OK' if ok else 'NOT REJECTED'}")

    sample = Path(args.audio_dir) / picks.iloc[0].audio_path
    checks = [
        ("unknown word", {"prompt_id": "X99"}, "a.wav", sample.read_bytes(), 400),
        ("empty file", {"prompt_id": picks.iloc[0].id}, "a.wav", b"", 422),
        ("silent WAV", {"prompt_id": picks.iloc[0].id}, "s.wav", silent_wav(), 422),
        ("not audio", {"prompt_id": picks.iloc[0].id}, "x.wav", b"this is not audio" * 10, None),
        ("missing file", {"prompt_id": picks.iloc[0].id}, None, None, 422),
    ]
    for name, fields, fname, data, want in checks:
        status, body = post(base + "/api/check", fields, fname, data)
        ok = (status == want) if want else (400 <= status < 600 and "error" in body)
        failures += not ok
        print(f"{name:<13} -> {status} {body.get('error', body.get('detail', ''))!s:.90} | {'OK' if ok else 'UNEXPECTED'}")

    print("ALL OK" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)


def silent_wav(seconds=1.0, rate=16000):
    import io
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


if __name__ == "__main__":
    main()
