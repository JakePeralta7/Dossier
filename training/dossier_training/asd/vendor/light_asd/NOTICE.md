# NOTICE — vendored Light-ASD

Source: https://github.com/Junhua-Liao/Light-ASD (CVPR 2023).

Files copied unmodified except for package-relative imports in
`model/Model.py`:

- `model/Encoder.py`, `model/Classifier.py`, `model/Model.py`
- `README.md` (upstream)
- `weight/pretrain_ava_cvpr.pt` — `weight/pretrain_AVA_CVPR.model` upstream,
  renamed to match Dossier's `ASD_MODEL_FILENAME`.
- `LICENSE` (MIT, Copyright (c) 2023 Liao Junhua)

Not copied: the AVA dataset, the Columbia demo, the S3FD face detector, and
the upstream training/evaluation scripts (Dossier has its own dataset and loop).

The upstream code and weights are MIT licensed; see `LICENSE`. Dossier's
fine-tuned checkpoint is derived from these weights and inherits the MIT
terms. The paper is:

> Junhua Liao, Haihan Duan, Kanghui Feng, Wanbing Zhao, Yanbing Yang,
> Liangyin Chen. *A Light Weight Model for Active Speaker Detection.* CVPR 2023.
