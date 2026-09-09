"""单次任务在 stage 之间传递的上下文。

stage 之间只通过 artifacts 传路径，禁止隐式全局状态或 chdir。
键名见 core.paths 中以 ARTIFACT_ 开头的常量。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from model.pipeline.config import RestoreOptions


@dataclass
class PipelineContext:
    job_id: str
    input_path: Path          # Java 落盘的原始上传图
    work_dir: Path            # tmp/{job_id}，各 stage 在此写子目录
    options: RestoreOptions
    artifacts: dict[str, Path] = field(default_factory=dict)  # stage 间传递的产物路径

    def __post_init__(self) -> None:
        self.input_path = Path(self.input_path).resolve()
        self.work_dir = Path(self.work_dir).resolve()

    def set_artifact(self, key: str, path: Path) -> None:
        self.artifacts[key] = Path(path).resolve()

    def get_artifact(self, key: str) -> Path:
        if key not in self.artifacts:
            raise KeyError(f"artifact 未设置: {key}")
        return self.artifacts[key]
