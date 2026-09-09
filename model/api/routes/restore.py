"""POST /v1/restore — 校验入参后转调 pipeline，不写推理逻辑。

调用方（Java）须传入本进程可读的绝对路径；同步阻塞直到整条流水线结束。
业务失败时 HTTP 仍为 200，看响应体 success 字段。
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from model.api.deps import get_pipeline
from model.api.schemas.request import RestoreRequest
from model.api.schemas.response import RestoreResponse
from model.core.settings import get_settings
from model.pipeline.config import RestoreOptions

router = APIRouter(tags=["restore"])


@router.post("/restore", response_model=RestoreResponse)
def restore_image(
    body: RestoreRequest,
    restore_pipeline=Depends(get_pipeline),
) -> RestoreResponse:
    settings = get_settings()

    # 按 with_scratch / hr 组合决定需要哪些权重；缺任一则 503，避免跑到一半才崩
    missing = settings.missing_checkpoints(
        with_scratch=body.with_scratch,
        hr=body.hr,
    )
    if missing:
        missing_detail = [
            {"id": rel, "path": str(path)} for rel, path in missing
        ]
        raise HTTPException(
            status_code=503,
            detail={
                "message": "缺少模型权重，无法开始修复",
                "hint": "在 reminiscence 根目录运行: .\\model\\scripts\\download_official_checkpoints.ps1",
                "checkpoint_root": str(settings.checkpoint_root),
                "with_scratch": body.with_scratch,
                "hr": body.hr,
                "missing": missing_detail,
            },
        )

    # hr 与 with_scratch 的约束在 RestoreOptions 里统一校验
    try:
        options = RestoreOptions(
            with_scratch=body.with_scratch,
            hr=body.hr,
            gpu_id=body.gpu_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result = restore_pipeline(
        job_id=body.job_id,
        input_path=body.input_path,
        work_dir=body.work_dir,
        options=options,
    )

    # pipeline 内部用 Path；JSON 序列化必须转成 str
    stage_outputs = {k: str(v) for k, v in result.stage_outputs.items()}
    return RestoreResponse(
        job_id=result.job_id,
        success=result.success,
        final_output=str(result.final_output) if result.final_output else None,
        stage_outputs=stage_outputs,
        error_message=result.error_message,
    )
