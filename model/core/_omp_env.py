"""Windows OpenMP 冲突 workaround（须在 import torch/numpy/cv2 之前 import）。"""

from __future__ import annotations

import os

# PyTorch + numpy/MKL/opencv 各带 OpenMP 时，推理/验证阶段可能 abort
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
