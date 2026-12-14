"""Runtime device settings for the vendored MetaDistill optimizers.

The upstream project selects ``cuda`` at import time.  The benchmark runner
must instead obey its explicit ``--device`` setting, so allocations resolve
the device lazily through :func:`device`.
"""

from __future__ import annotations

import torch


DTYPE = torch.float64
_DEVICE = torch.device("cpu")


def configure_device(value: str | torch.device) -> torch.device:
    global _DEVICE
    selected = torch.device(value)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"MetaDistill requested {selected}, but CUDA is unavailable")
    _DEVICE = selected
    return _DEVICE


def device() -> torch.device:
    return _DEVICE

