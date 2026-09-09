"""Stage 2：dlib 检测并对齐人脸，写入 stage_2_detection_output。

未检测到人脸时不抛错，只打 warning；下游 face_enhance / face_blend 会因
crop 目录为空而 should_run=False，orchestrator 直接返回 stage1 的 final 副本。
"""

from __future__ import annotations

import warnings

from model.core import paths
from model.core.io import ensure_dir, list_images
from model.core.logging import get_logger, log_stage_event
from model.core.exceptions import NoFaceDetectedWarning
from model.pipeline.context import PipelineContext
from model.stages.base import BaseStage
from model.stages.face_detect import runner


class FaceDetectStage(BaseStage):
    name = "face_detect"

    def run(self, ctx: PipelineContext) -> None:
        logger = get_logger(__name__)
        log_stage_event(logger, "stage_start", job_id=ctx.job_id, stage=self.name)

        input_dir = ctx.get_artifact(paths.ARTIFACT_RESTORED_IMAGE_DIR)
        out_dir = ensure_dir(ctx.work_dir / paths.STAGE2_OUTPUT)
        runner.run_face_detect(input_dir, out_dir, hr=ctx.options.hr)

        if not list_images(out_dir):
            logger.warning(
                "no face detected",
                extra={"job_id": ctx.job_id, "stage": self.name},
            )
            warnings.warn("No face detected", NoFaceDetectedWarning)

        ctx.set_artifact(paths.ARTIFACT_FACE_CROP_DIR, out_dir)
        log_stage_event(logger, "stage_done", job_id=ctx.job_id, stage=self.name)
