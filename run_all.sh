#!/usr/bin/env bash
# Reproduce every number and the demo from the frozen split (Linux/macOS/Colab, Python 3.12).
# Needs the private corpus in data/raw (python -m member_b.prepare_local_data).
# runs/final is frozen once its test set has been evaluated (runs/final/TEST_EVALUATED.json):
# the two Member C steps are then skipped and the committed classifiers are used as they are.
set -euo pipefail
export PYTHONIOENCODING=utf-8
python -m pytest member_b/tests -q
python -m member_b.run_baseline --batch-size 1 --device cpu
python -m member_b.verify_outputs
if [ -f runs/final/TEST_EVALUATED.json ]; then
  echo "== C: runs/final is frozen (test already evaluated once); skipping training and the test run"
else
  python -m member_c.train_words
  python -m member_c.train_words --final-test
fi
python -m member_d.integration_test --all --latency 50
python app.py
