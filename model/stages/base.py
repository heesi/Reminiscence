"""Pipeline stage 抽象基类。

约定：
  - stage.py 适配 PipelineContext，runner.py 放算法
  - 产出写入 ctx.artifacts，键名用 core.paths 常量
  - should_run 默认 True；下游 stage 可因上游无产出而跳过
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from model.pipeline.context import PipelineContext


class BaseStage(ABC):
    name: str

    @abstractmethod
    def run(self, ctx: PipelineContext) -> None:
        ...

    def should_run(self, ctx: PipelineContext) -> bool:
        return True
