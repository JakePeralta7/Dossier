"""M7 voice fine-tune: dataset, trainer, exporter and threshold calibration.

Importing the package is torch-free. ``config``, ``dataset`` and ``calibrate``
need only numpy and the standard library; ``train`` and ``export`` import torch
inside their entry points. The vendored 3D-Speaker source lives under
``vendor/3d_speaker`` and keeps its Apache-2.0 license.
"""

from __future__ import annotations

__all__: list[str] = []
