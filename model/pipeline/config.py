"""流水线配置，字段对应原 run.py 的 CLI 参数。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RestoreOptions:
    with_scratch: bool = False
    hr: bool = False
    gpu_id: str = "0"
    # 256 人脸默认权重；hr=True 时在 __post_init__ 里改为 FaceSR_512
    checkpoint_name: str = "Setting_9_epoch_100"

    def __post_init__(self) -> None:
        if self.hr and not self.with_scratch:
            raise ValueError("HR 模式需要 with_scratch=True")
        if self.hr:
            object.__setattr__(self, "checkpoint_name", "FaceSR_512")
