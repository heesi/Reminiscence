"""流水线编排 — 替代原 run.py 的 in-process 调度。

顺序与原项目一致：
  0 scratch_detect（可选）
  1 global_restore
  2 face_detect → 3 face_enhance → 4 face_blend（有人脸才继续）
全图修完后会先写一份 final_output，无人脸时可直接返回。
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from model.core import paths
from model.core.io import copy_stage1_to_final, ensure_dir
from model.core.logging import get_logger, log_stage_event
from model.core.exceptions import StageError
from model.pipeline.config import RestoreOptions
from model.pipeline.context import PipelineContext
from model.pipeline.result import RestoreResult
from model.stages.face_blend.stage import FaceBlendStage
from model.stages.face_detect.stage import FaceDetectStage
from model.stages.face_enhance.stage import FaceEnhanceStage
from model.stages.global_restore.stage import GlobalRestoreStage
from model.stages.scratch_detect.stage import ScratchDetectStage


def _copy_stage1_to_final(ctx: PipelineContext) -> None:
    """对应原 run.py 在 stage 2 之前复制 stage1 结果到 final_output 的逻辑。"""
    restored = ctx.get_artifact(paths.ARTIFACT_RESTORED_IMAGE_DIR)
    final_dir = ensure_dir(ctx.work_dir / paths.FINAL_OUTPUT)
    copy_stage1_to_final(restored, final_dir)
    ctx.set_artifact(paths.ARTIFACT_FINAL_OUTPUT_DIR, final_dir)


def _build_result(ctx: PipelineContext, *, success: bool, error: str | None = None) -> RestoreResult:
    final_dir = ctx.artifacts.get(paths.ARTIFACT_FINAL_OUTPUT_DIR)
    final_output = None
    if final_dir and final_dir.is_dir():
        images = sorted(final_dir.iterdir())
        if images:
            # 单图任务返文件路径；批处理时可能有多张，返目录
            final_output = images[0] if len(images) == 1 else final_dir

    return RestoreResult(
        job_id=ctx.job_id,
        success=success,
        final_output=final_output,
        stage_outputs=dict(ctx.artifacts),
        error_message=error,
    )


def restore(
    job_id: str,
    input_path: str | Path,
    work_dir: str | Path,
    options: RestoreOptions | None = None,
) -> RestoreResult:
    """单次修复入口。work_dir 下会生成 stage_* 与 final_output 子目录。"""
    logger = get_logger(__name__)
    opts = options or RestoreOptions()
    ctx = PipelineContext(
        job_id=job_id or str(uuid4()),
        input_path=Path(input_path),
        work_dir=ensure_dir(Path(work_dir)),
        options=opts,
    )

    try:
        if opts.with_scratch:
            ScratchDetectStage().run(ctx)

        GlobalRestoreStage().run(ctx)
        _copy_stage1_to_final(ctx)

        # should_run 为 False 时跳过；例如未检测到人脸
        if FaceDetectStage().should_run(ctx):
            FaceDetectStage().run(ctx)
        if FaceEnhanceStage().should_run(ctx):
            FaceEnhanceStage().run(ctx)
        if FaceBlendStage().should_run(ctx):
            FaceBlendStage().run(ctx)

        log_stage_event(logger, "pipeline_done", job_id=ctx.job_id)
        return _build_result(ctx, success=True)
    except StageError as exc:
        # stage 主动抛出的可预期错误
        log_stage_event(logger, "pipeline_failed", job_id=ctx.job_id, error=str(exc))
        return _build_result(ctx, success=False, error=str(exc))
    except Exception as exc:
        # 兜底，避免 HTTP 层 500；错误信息写入 error_message
        log_stage_event(logger, "pipeline_failed", job_id=ctx.job_id, error=str(exc))
        return _build_result(ctx, success=False, error=str(exc))
