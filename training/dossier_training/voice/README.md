# Voice fine-tune (M7)

The recipe lives in this package and the narrative/provenance document is
`training/voice/README.md`.

- `dataset.py` — confirmed-turn utterances, episode-held-out split, manifests.
- `config.py` — torch-free options and generated 3D-Speaker config.
- `train.py` — vendor trainer subprocess and calibration embeddings.
- `export.py` — 192-d ONNX export for `app.embed.voice.Eres2NetOnnxEmbedder`.
- `ecapa.py` — pinned SpeechBrain ECAPA-TDNN → `ecapa.onnx` export for
  `app.embed.voice.EcapaOnnxEmbedder` (`export-ecapa`, `--ecapa-fetch`).
- `calibrate.py` — leave-one-episode-out threshold sweep and `thresholds.toml`.
- `vendor/3d_speaker/` — Apache-2.0 source; see its `LICENSE` and `NOTICE.md`.
