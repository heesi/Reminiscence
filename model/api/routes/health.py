"""GET /v1/health — 按修复模式检查权重、dlib、CUDA。

query 参数 with_scratch / hr 决定检查哪套 checkpoint（与 restore 请求一致）。
status 语义：
  ok       — 权重与 dlib 齐全，CUDA 可用
  degraded — 文件齐但 CUDA/torch 不可用，推理可能失败
  fail     — 缺权重或缺 dlib 预测器
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from model import __version__
from model.api.deps import get_app_settings
from model.api.schemas.response import CheckpointStatus, HealthResponse
from model.core.device import cuda_available, cuda_device_count, torch_installed
from model.core.settings import Settings

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(
    settings: Settings = Depends(get_app_settings),
    with_scratch: bool = Query(False, description="是否检查划痕修复模式所需权重"),
    hr: bool = Query(False, description="是否检查高分辨率模式所需权重"),
) -> HealthResponse:
    missing: list[CheckpointStatus] = []
    for spec in settings.checkpoints_for_mode(with_scratch=with_scratch, hr=hr):
        path = settings.resolve_checkpoint(spec.relative_path)
        if not path.exists():
            missing.append(
                CheckpointStatus(
                    path=str(path),
                    exists=False,
                    description=spec.description,
                )
            )

    dlib_ok = settings.dlib_predictor_path.exists()
    cuda_ok = cuda_available()
    has_torch = torch_installed()

    if missing or not dlib_ok:
        status = "fail"
    elif not has_torch or not cuda_ok:
        status = "degraded"
    else:
        status = "ok"

    return HealthResponse(
        status=status,
        version=__version__,
        cuda_available=cuda_ok,
        cuda_device_count=cuda_device_count(),
        dlib_predictor_exists=dlib_ok,
        dlib_predictor_path=str(settings.dlib_predictor_path),
        checkpoint_root=str(settings.checkpoint_root),
        weight_profile=settings.weight_profile,
        scratch_detection_source=settings.scratch_detection_source(),
        global_restoration_source=settings.global_restoration_source(),
        missing_checkpoints=missing,
    )
