"""单卡训练/推理用的 DataParallel 占位（原 detection_models 依赖）。"""

from __future__ import annotations

import torch.nn as nn


class DataParallelWithCallback(nn.Module):
    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)
