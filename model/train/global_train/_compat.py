"""Training helpers for newer torchvision (Scale -> Resize)."""

from __future__ import annotations

from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as T


def legacy_scale(size: int, method=Image.BICUBIC):
    """Replace removed torchvision Scale with Resize."""
    try:
        return T.Scale(size, method)
    except AttributeError:
        return T.Resize(size, interpolation=method)


def model_module(model: nn.Module) -> nn.Module:
    """Return .module when wrapped in DataParallel."""
    return model.module if isinstance(model, nn.DataParallel) else model
