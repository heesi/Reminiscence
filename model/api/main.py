"""FastAPI 应用入口。

挂载 /v1/health、/v1/restore；lifespan 里初始化日志。
"""

from __future__ import annotations

import model.core._omp_env  # noqa: F401  # before torch/numpy/cv2

import torch  # noqa: F401  # Windows: 先于 skimage/cv2 链预加载，避免 fbgemm.dll 误报

from contextlib import asynccontextmanager

from fastapi import FastAPI

from model import __version__
from model.api.routes import health, restore
from model.core.logging import setup_logging
from model.core.settings import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Reminiscence 模型服务",
        version=__version__,
        description="老照片修复推理 API",
        lifespan=lifespan,
    )
    app.include_router(health.router, prefix="/v1")
    app.include_router(restore.router, prefix="/v1")
    return app


app = create_app()
