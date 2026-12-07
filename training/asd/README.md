# ASD recipe (M6) — location

The M6 ASD recipe follows the plan's package layout (§12): the code, vendor
tree, notices, and tests live under **`training/dossier_training/asd/`**, not in
this non-package directory. Read `training/dossier_training/asd/README.md` for
the dataset/label rule, training, and export contract.

Provenance and license (also recorded in
`training/dossier_training/asd/vendor/light_asd/NOTICE.md`):

- Upstream: https://github.com/Junhua-Liao/Light-ASD (CVPR 2023),
  Copyright (c) 2023 Liao Junhua, **MIT License**.
- Vendored: `model/{Encoder,Classifier,Model}.py` (package-relative imports
  only), `README.md`, `LICENSE`, and `weight/pretrain_ava_cvpr.pt`
  (upstream `weight/pretrain_AVA_CVPR.model`).
- Not vendored: AVA/TalkSet/Columbia datasets, demo scripts, the S3FD detector,
  and the upstream training/evaluation loops (Dossier has its own).
- Dossier's fine-tuned checkpoint is a derivative of the MIT weights and keeps
  the MIT terms and notice.
