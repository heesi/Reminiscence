"""Stage 1：全图修复（Pix2PixHD 映射）。

有划痕：读 stage0 的 input+mask 走 scratch 分支，可选 hr（Patch Attention）。
无划痕：直接读 ctx.input_path 走 quality 分支。
"""

from __future__ import annotations

from model.core import paths
from model.core.io import ensure_dir
from model.core.logging import get_logger, log_stage_event
from model.core.settings import get_settings
from model.pipeline.context import PipelineContext
from model.stages.base import BaseStage
from model.stages.global_restore import runner


class GlobalRestoreStage(BaseStage):
    name = "global_restore"

    def run(self, ctx: PipelineContext) -> None:
        logger = get_logger(__name__)
        log_stage_event(logger, "stage_start", job_id=ctx.job_id, stage=self.name)
        settings = get_settings()
        stage1_dir = ensure_dir(ctx.work_dir / paths.STAGE1_OUTPUT)

        if ctx.options.with_scratch:
            runner.run_scratch_restore(
                test_input=ctx.get_artifact(paths.ARTIFACT_SCRATCH_INPUT_DIR),
                test_mask=ctx.get_artifact(paths.ARTIFACT_SCRATCH_MASK_DIR),
                outputs_dir=stage1_dir,
                gpu_ids=ctx.options.gpu_id,
                hr=ctx.options.hr,
                settings=settings,
            )
        else:
            runner.run_quality_restore(
                test_input=ctx.input_path,
                outputs_dir=stage1_dir,
                gpu_ids=ctx.options.gpu_id,
                settings=settings,
            )

        restored_dir = stage1_dir / paths.STAGE1_RESTORED_IMAGE
        ctx.set_artifact(paths.ARTIFACT_RESTORED_IMAGE_DIR, restored_dir)
        log_stage_event(logger, "stage_done", job_id=ctx.job_id, stage=self.name)
