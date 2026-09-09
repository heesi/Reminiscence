"""GPU / torch 设备相关工具。"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _import_torch():
    try:
        import torch
    except ImportError:
        return None
    return torch


def get_torch_device(gpu_id: str | None = None):
    """返回用于推理的 torch.device。

    CUDA 不可用时回退到 CPU（仅适合健康检查；
    生产推理必须使用 GPU）。
    """
    torch = _import_torch()
    if torch is None:
        raise RuntimeError("未安装 PyTorch")

    if gpu_id is None:
        gpu_id = "0"

    if not torch.cuda.is_available():
        logger.warning("CUDA 不可用，使用 CPU")
        return torch.device("cpu")

    # 兼容原 run.py 的逗号分隔 GPU id，取第一个
    first_id = gpu_id.split(",")[0].strip()
    return torch.device(f"cuda:{first_id}")


def cuda_available() -> bool:
    torch = _import_torch()
    if torch is None:
        return False
    return torch.cuda.is_available()


def cuda_device_count() -> int:
    torch = _import_torch()
    if torch is None:
        return 0
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def torch_installed() -> bool:
    return _import_torch() is not None
