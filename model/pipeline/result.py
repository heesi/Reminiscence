"""流水线执行结果，由 orchestrator 返回给 API 层。

success=False 时 final_output 可能仍指向 stage1 副本，取决于失败发生在哪一步。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RestoreResult:
    job_id: str
    success: bool
    final_output: Path | None = None  # 结果图或结果目录
    stage_outputs: dict[str, Path] = field(default_factory=dict)  # 各 stage 产物路径
    error_message: str | None = None
