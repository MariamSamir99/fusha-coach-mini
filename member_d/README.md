# Member D — demo, integration, packaging

Turns the pipeline into something that runs in front of the class, with numbers
that match the report.

## Status (2026-12-18): done, verified

| What | Where | Result |
|---|---|---|
| App | `app.py` (FastAPI server) + `web/` (page, style, script) | 16 prompts (H01-H08, S01-S08) in two contrast tabs; one-tap recording that stops by itself after 4 s and is checked straight away, or upload; decision banner, probability gauge with the decision line, tip, waveform with the focus sound shaded, replay, details; a clear message for every failure (microphone blocked or missing, empty, silent or unreadable audio, server down); a recording that does not sound like the shown word gets "That did not sound like the word" instead of a score |
| Live-recording guards | `member_d/checks.py`, set by `member_d/calibrate_checks.py` -> `checks_report.md` | before scoring a live recording the app (1) cuts the silence and room noise around it, so it looks like the short corpus clips, and (2) checks that the shown word explains the recording better than every other word it knows. Fitted on train only, measured on validation; the classifier, its thresholds and the test results are unchanged |
| App check | `member_d/app_check.py` | calls the running app's `POST /api/check` with held-out clips: clips the guards let through must match `runs/final/preds.csv` (decision and probability); the same clips sent while another word is shown must come back as `wrong_word`; plus the error paths |
| Pipeline used by the app | `member_d/pipeline.py` | imports Member B's `preprocess`, recogniser and feature code and Member C's saved models and decision rule; loads everything once |
| Integration test | `member_d/integration_test.py` -> `integration_report.md` | all 323 held-out rows: **0 mismatches** against `runs/final/preds.csv` (largest probability difference 2e-16) |
| Latency | `member_d/latency.md` | mean 280 ms, p95 470 ms per clip on a laptop CPU; recogniser load about 8 s at start-up |
| Packaging | `Dockerfile`, `requirements-docker.txt`, `.dockerignore` | CPU image, recogniser baked in at build time, runs offline as a non-root user, health check on port 7860 |
| Docker check | `member_d/integration_report_docker.md` | built from a clean cache (about 5.6 GB on disk, mostly torch and the 1.26 GB recogniser); container healthy, loads in about 5 s; `/api/check` tested with real clips (`member_d/app_check.py`), in WAV, MP3, M4A, WebM and OGG; all 323 held-out rows give the **same decision** inside the container. Probabilities differ from the Windows-produced `preds.csv` by at most 1.4e-5 (different CPU kernels), so the container run uses `--tol 1e-4` |

Run it: `docker build -t fusha-coach-mini .` then `docker run --rm -p 7860:7860 fusha-coach-mini`, or
`python app.py` in a Python 3.12 environment with `requirements-docker.txt` installed (see the root README).
Environment variables: `FUSHA_RUNS_DIR` (another trained run), `FUSHA_DEVICE` (`cpu` or `cuda`),
`FUSHA_HOST`, `FUSHA_PORT` (default 127.0.0.1:7860; the image listens on 0.0.0.0).

HTTP API used by the page (and by `member_d/app_check.py`):

- `GET /api/prompts`: the 16 words with the highlighted letter.
- `POST /api/check` (multipart: `prompt_id`, `audio`): decision (`correct`, `needs_practice`,
  `uncertain` or `wrong_word`), probability, threshold, band, tip, waveform envelope, target position,
  `trimmed`, `word_check` and details; errors come back as `{"error": "..."}` with 4xx/5xx.
- `GET /healthz`: used by the Docker health check.

```powershell
python -m member_d.app_check --url http://127.0.0.1:7860 --per-decision 3
```

The browser records raw PCM with the Web Audio API and sends a 16-bit WAV, so recording needs no codec
on the server; uploads in other formats (MP3, M4A, OGG, WebM) are decoded with ffmpeg. Recording needs
the page at `http://localhost` (or https): browsers block the microphone on plain http from another host.
`requirements-docker.txt` still installs gradio 5.50.0: the app no longer imports it, but it pins the
fastapi/uvicorn/python-multipart versions verified here; `requirements-demo.txt` lists them directly.

Design notes:

- The decision is about the **word**, with the evidence centred on the highlighted letter, because
  the corpus labels are word-level (`member_a/label_findings.md`).
- One clip at a time (batch size 1) in both the app and the evaluation, so the numbers match exactly.
- Recordings are written to a temporary file only while they are scored and deleted straight after; nothing is stored.
- Arabic inside English text is isolated with `<bdi>`, and the highlighted letter is split into its
  own span with zero-width joiners so it keeps its joined shape and its colour.

## Demo script (3 minutes)

1. Open the app, point at the two contrasts and the highlighted letter.
2. A clean take of H04 مرحباً: **Correct**; show the shaded sound and the details.
3. A take labelled mispronounced, e.g. of H02 الذهاب: **Needs practice** with the tip.
4. A take near the decision line: **Uncertain, please retry** (the abstention band).
   Ready-made examples for steps 2-4: rows of `runs/final/preds.csv` whose `text` matches a prompt,
   filtered by `decision` (the audio stays in `data/raw`, it is not in the repo).
5. Close on the numbers: fewer false rejections than the baseline, fewer errors caught, and why
   (`runs/final/comparison.md`).

## Deliverables

| File | Contents |
|---|---|
| `app.py`, `web/` | FastAPI server and the single-page interface |
| `member_d/latency.md` | per-stage timing: preprocess / inference / features / classify |
| `requirements-demo.txt` | pinned dependencies |
| demo script | 3-minute walkthrough, including one "uncertain — retry" case |

## App behaviour

1. Pick a prompt from the list (10–20 prompts, target letter highlighted).
2. Record from the microphone or upload a file.
3. Output: decision (`correct` / `needs practice` / `uncertain — please retry`),
   probability, one short English articulation tip for that contrast, retry button.

## Integration rules (the part that actually matters)

- Import `preprocess()` from `member_b/preprocess.py` — do not reimplement it.
- Load the model and the saved threshold once at startup, not per request.
- The abstention threshold is the one selected on validation by Member C,
  never a hardcoded 0.5.
- The predicted decision for a given file must be identical to the row in
  `runs/final/preds.csv`.

## Integration test

Run 10 real files through the app and diff against `runs/*/preds.csv`.
Any mismatch is a bug in the demo, not in the model.
Done with every held-out row instead of 10: `python -m member_d.integration_test --all` (default: a fixed 10-clip sample).
Inside Docker, with the corpus mounted read-only:

```powershell
docker run --rm -v "${PWD}\data\raw:/data/raw:ro" -v "${PWD}\runs\final\preds.csv:/data/preds.csv:ro" `
  fusha-coach-mini python -m member_d.integration_test --all --tol 1e-4 `
  --preds /data/preds.csv --audio-dir /data/raw --report /tmp/integration_report.md
```

## Packaging checklist

- [x] clean install: the Docker image builds from `requirements-docker.txt` alone
- [x] `python app.py` starts without warnings
- [x] no audio, no gated files, no `*.parquet` committed
- [x] `.gitignore` still covers `data/raw/` and `data/annotations.csv`
- [x] latency figures recorded (mean and p95)

## Review duty

You review Member B's feature extraction (is it reproducible from the README?).
