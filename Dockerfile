# FushaCoach Mini - demo image (CPU). Build:  docker build -t fusha-coach-mini .
# Run:  docker run --rm -p 7860:7860 fusha-coach-mini   then open http://localhost:7860
# Graded image: ghcr.io/moamen-elsharkawy/proj-g22:submission (kind web, port 7860, health path /)
# The recogniser weights are downloaded once at build time, so the container runs offline.
# No audio, annotation or feature file of the corpus is copied into the image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf MPLCONFIGDIR=/tmp/matplotlib GRADIO_TEMP_DIR=/tmp/gradio

RUN apt-get update \
 && apt-get install -y --no-install-recommends libsndfile1 ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-docker.txt .
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-docker.txt

# Member B code, then bake the pinned recogniser into the image (about 1.3 GB)
COPY member_b/__init__.py member_b/model.py member_b/preprocess.py member_b/phonemes.py \
     member_b/alignment.py member_b/extract_features.py member_b/
RUN python -c "from member_b.model import Recognizer; r = Recognizer('cpu'); print('recogniser ok, vocab', len(r.vocab))"

# Member C decision rule and fitted classifiers, Member D pipeline and app, Member A prompts
COPY member_c/__init__.py member_c/decision.py member_c/
COPY runs/final/config.json runs/final/model_H.joblib runs/final/model_S.joblib runs/final/
COPY member_d/__init__.py member_d/pipeline.py member_d/checks.py member_d/integration_test.py member_d/app_check.py member_d/
COPY docs/prompts.csv docs/
COPY web/ web/
COPY app.py .

RUN useradd --create-home --uid 1000 app && mkdir -p /tmp/matplotlib && chown -R app /tmp/matplotlib
USER app

# Grading machine: read-only root filesystem, only /tmp and /out writable, /tmp empty at run time
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FUSHA_HOST=0.0.0.0 FUSHA_PORT=7860 FUSHA_OUT_DIR=/out \
    HOME=/tmp XDG_CACHE_HOME=/tmp/cache TORCH_HOME=/tmp/torch NUMBA_CACHE_DIR=/tmp/numba
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/healthz', timeout=8)"
CMD ["python", "app.py"]
