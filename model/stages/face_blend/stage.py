"""Stage 4：增强人脸仿射回贴到全图，写入 final_output。

在 stage1 全图上再次检测 landmark，与 each_img 中同名 crop 配对；
直方图匹配 + 羽化融合，减轻边界色差。
"""

from __future__ import annotations

from model.core import paths
from model.core.io import ensure_dir, list_images
from model.core.logging import get_logger, log_stage_event
from model.pipeline.context import PipelineContext
from model.stages.base import BaseStage
from model.stages.face_blend import runner


class FaceBlendStage(BaseStage):
    name = "face_blend"

    def should_run(self, ctx: PipelineContext) -> bool:
        try:
            enhanced = ctx.get_artifact(paths.ARTIFACT_FACE_ENHANCED_DIR)
        except KeyError:
            return False
        return bool(list_images(enhanced))

    def run(self, ctx: PipelineContext) -> None:
        logger = get_logger(__name__)
        log_stage_event(logger, "stage_start", job_id=ctx.job_id, stage=self.name)

        final_dir = ensure_dir(ctx.work_dir / paths.FINAL_OUTPUT)
        runner.run_face_blend(
            origin_dir=ctx.get_artifact(paths.ARTIFACT_RESTORED_IMAGE_DIR),
            replace_dir=ctx.get_artifact(paths.ARTIFACT_FACE_ENHANCED_DIR),
            save_dir=final_dir,
            hr=ctx.options.hr,
        )
        ctx.set_artifact(paths.ARTIFACT_FINAL_OUTPUT_DIR, final_dir)
        log_stage_event(logger, "stage_done", job_id=ctx.job_id, stage=self.name)
