"""Compose/Dockerfile wiring: dev worker-gpu must carry CUDA libraries.

Config-level only (no image build): the prod ``gpu`` stage already syncs
the ``worker-gpu`` extra; the dev overlay previously targeted the plain
``dev`` stage without that extra, so the dev-overlay worker-gpu had the
onnxruntime-gpu wheel but no CUDA runtime libraries and ASD sessions fell
back (loudly) to CPU. The cpu ``dev`` worker must stay free of the extra.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _stages() -> dict[str, str]:
    text = (ROOT / "docker" / "worker.Dockerfile").read_text(encoding="utf-8")
    stages: dict[str, str] = {}
    current: str | None = None
    body: list[str] = []
    for line in text.splitlines():
        match = re.match(r"FROM\s+\S+\s+AS\s+(\S+)", line)
        if match:
            if current is not None:
                stages[current] = "\n".join(body)
            current = match.group(1)
            body = []
        elif current is not None:
            body.append(line)
    if current is not None:
        stages[current] = "\n".join(body)
    return stages


def test_dev_gpu_stage_carries_worker_gpu_extra() -> None:
    stages = _stages()
    assert "--extra worker-gpu" in stages["dev-gpu"]
    assert "--extra worker-gpu" in stages["gpu"]
    # CPU workers unchanged: neither dev nor runtime sync the CUDA libs.
    assert "--extra worker-gpu" not in stages["dev"]
    assert "--extra worker-gpu" not in stages["runtime"]


def test_compose_targets_match_stages() -> None:
    dev = yaml.safe_load((ROOT / "compose.override.yaml").read_text(encoding="utf-8"))
    prod = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    assert dev["services"]["worker-gpu"]["build"]["target"] == "dev-gpu"
    assert dev["services"]["worker"]["build"]["target"] == "dev"
    assert prod["services"]["worker-gpu"]["build"]["target"] == "gpu"
    assert prod["services"]["worker"]["build"]["target"] == "runtime"
