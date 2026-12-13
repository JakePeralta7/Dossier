# onnxruntime shim

Empty metapackage named onnxruntime (version 1.24.4) whose only
dependency is onnxruntime-gpu==1.24.4. Referenced from the root
pyproject [tool.uv.sources] as the single source for the
onnxruntime requirement (direct worker dep and transitive via
faster-whisper), so onnxruntime-gpu is deterministically the
only distribution providing the onnxruntime module in every
environment. Ships no module files of its own, so there is no
file-level collision to race over. See the comment at
[tool.uv.sources] in the root pyproject for tested-and-rejected
alternatives.
