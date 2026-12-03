# Implementation and verification status (2026-12-03)

- Source code for preprocessing, recognition, alignment, features and baseline is implemented.
- Frozen dataset split is unchanged; SHA256 verified against all 4,841 downloaded audio records, including their metadata.
- Canonical vocabulary covers all 100 unique prompts.
- `pytest member_b/tests -q`: **5 passed** (four algorithm tests and one synthetic end-to-end output-contract test).
- Real audio preprocessing audit: **4,841/4,841 passed, zero failures**, median duration 0.63 seconds after preprocessing.
- Pinned real checkpoint downloaded and file size verified: 1,262,135,432 bytes.
- Real model inference, actual feature table and measured baseline metrics are **not yet verified**. CUDA-enabled PyTorch installation is the remaining prerequisite. Do not interpret mock results as scientific results.
- CPU Dockerfile is provided; image build not verified.
- Word-level, no-target and H+S policies are explicit in docs/features.md.
- No per-recording corpus derivatives may be published until permission is established.