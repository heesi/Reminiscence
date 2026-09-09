"""FastAPI 依赖：配置与流水线入口单例。

get_app_settings / get_pipeline 用 lru_cache，进程内只初始化一次。
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from model.core.settings import Settings, get_settings

if TYPE_CHECKING:
    from model.pipeline.orchestrator import restore as RestoreFn


@lru_cache
def get_app_settings() -> Settings:
    return get_settings()


@lru_cache
def get_pipeline() -> "RestoreFn":
    # 延迟 import，避免 settings 未就绪时拉起重模块
    from model.pipeline import orchestrator

    return orchestrator.restore
