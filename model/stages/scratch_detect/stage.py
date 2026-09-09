"""Stage 0：划痕检测（UNet），仅 with_scratch=True 时执行。

产出 scratch_input_dir / scratch_mask_dir，供 global_restore 走划痕分支。
"""

from __future__ import annotations

from model.core import paths
from model.core.io import ensure_dir
from model.core.logging import get_logger, log_stage_event
from model.core.settings import get_settings
from model.pipeline.context import PipelineContext
from model.stages.base import BaseStage
from model.stages.scratch_detect import runner


class ScratchDetectStage(BaseStage):
    name = "scratch_detect"

    def should_run(self, ctx: PipelineContext) -> bool:
        return ctx.options.with_scratch

    def run(self, ctx: PipelineContext) -> None:
        logger = get_logger(__name__)
        log_stage_event(logger, "stage_start", job_id=ctx.job_id, stage=self.name)

        settings = get_settings()
        mask_root = ensure_dir(ctx.work_dir / paths.STAGE1_OUTPUT / paths.STAGE1_MASKS)
        ckpt = settings.resolve_checkpoint("global/detection/FT_Epoch_latest.pt")

        input_dir, mask_dir = runner.run_scratch_detect(
            test_path=ctx.input_path,
            output_dir=mask_root,
            gpu_id=ctx.options.gpu_id,
            checkpoint_path=ckpt,
            input_size="full_size",
        )
        ctx.set_artifact(paths.ARTIFACT_SCRATCH_INPUT_DIR, input_dir)
        ctx.set_artifact(paths.ARTIFACT_SCRATCH_MASK_DIR, mask_dir)
        log_stage_event(logger, "stage_done", job_id=ctx.job_id, stage=self.name)
