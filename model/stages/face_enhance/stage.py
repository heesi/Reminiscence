"""Stage 3：SPADE 人脸增强，读 crop 写 each_img。

should_run 依赖 stage2 是否产出 crop；hr 时 load_size=512、batch=1 并换 FaceSR_512 权重。
"""

from __future__ import annotations

from model.core import paths
from model.core.io import ensure_dir, list_images
from model.core.logging import get_logger, log_stage_event
from model.core.settings import get_settings
from model.pipeline.context import PipelineContext
from model.stages.base import BaseStage
from model.stages.face_enhance.runner import run_face_enhance


class FaceEnhanceStage(BaseStage):
    name = "face_enhance"

    def should_run(self, ctx: PipelineContext) -> bool:
        try:
            crop_dir = ctx.get_artifact(paths.ARTIFACT_FACE_CROP_DIR)
        except KeyError:
            return False
        return bool(list_images(crop_dir))

    def run(self, ctx: PipelineContext) -> None:
        logger = get_logger(__name__)
        log_stage_event(logger, "stage_start", job_id=ctx.job_id, stage=self.name)
        settings = get_settings()

        load_size = 512 if ctx.options.hr else 256
        batch_size = 1 if ctx.options.hr else 4
        checkpoint = ctx.options.checkpoint_name

        out_root = ensure_dir(ctx.work_dir / paths.STAGE3_OUTPUT)
        each_img = run_face_enhance(
            face_folder=ctx.get_artifact(paths.ARTIFACT_FACE_CROP_DIR),
            output_dir=out_root,
            gpu_ids=ctx.options.gpu_id,
            checkpoint_name=checkpoint,
            load_size=load_size,
            batch_size=batch_size,
            settings=settings,
        )
        ctx.set_artifact(paths.ARTIFACT_FACE_ENHANCED_DIR, each_img)
        log_stage_event(logger, "stage_done", job_id=ctx.job_id, stage=self.name)
