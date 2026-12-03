# Implementation and verification status (2026-12-03)

- Source code for preprocessing, recognition, alignment, features and baseline is implemented.
- Frozen dataset split is unchanged. Canonical vocabulary covers all 100 unique prompts.
- Four independent algorithm tests passed on Windows (resampling, edit alignment,
  synthetic CTC substitution, no-target/deletion cases).
- Real corpus parquet downloaded locally from its pinned revision.
- Full model inference, real feature table and measured baseline metrics are **not yet verified**.
  Large model/PyTorch downloads are the blocker; do not interpret mock results as scientific results.
- Dockerfile is provided as a CPU runner; image build is not verified.
- Word-level, no-target and H+S policies are explicit in docs/features.md.
- No per-recording corpus derivatives may be published until permission is established.
