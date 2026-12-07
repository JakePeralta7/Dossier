# 3D-Speaker — vendored source notice

This directory contains an unmodified subset of the 3D-Speaker repository:

- Upstream: https://github.com/alibaba-damo-academy/3D-Speaker
- Commit: `065629c313eaf1a01c65c640c46d77e61e9607b4` (2025-12-08)
- License: Apache License 2.0 (see `LICENSE` in this directory)

Vendored paths:

- `speakerlab/` — the upstream Python source tree
- `egs/3dspeaker/sv-eres2net/conf/eres2net.yaml`
- `egs/3dspeaker/sv-eres2net/conf/eres2net_lm.yaml`

Deliberately not vendored: datasets, model weights, documentation images,
examples, MOS/MUSAN/RIR corpora, and unrelated recipes. Nothing in this tree is
downloaded at test or image-build time.

## Why it is here

Dossier's M7 voice recipe fine-tunes ERes2Net on the show's confirmed
utterances and exports a 192-d ONNX embedder. Keeping the small upstream source
in-tree makes the training image reproducible without a network fetch during
build. `training/dossier_training/voice/train.py` runs the vendored
`speakerlab/bin/train.py` with a generated config.

## Apache-2.0 obligations

- The full `LICENSE` text ships next to this notice.
- The source files keep their upstream copyright headers.
- If Dossier distributes a container or source bundle containing this tree, it
  must include this notice and the Apache-2.0 text, and must state that the
  files were modified only where Dossier modified them (the vendored source is
  unmodified; Dossier wraps it from `dossier_training.voice`).
- Dossier does not claim endorsement by Alibaba DAMO Academy.

Third-party dependencies of the 3D-Speaker trainer (torch, torchaudio, scipy,
scikit-learn, etc.) are installed separately in the train image and carry their
own licenses.
