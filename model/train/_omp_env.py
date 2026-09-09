"""Re-export：训练脚本须在 import torch 之前加载 OpenMP workaround。"""

from __future__ import annotations

import model.core._omp_env  # noqa: F401
