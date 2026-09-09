"""HTTP 响应体；路径字段一律 str，便于 JSON 序列化。"""

from __future__ import annotations

from pydantic import BaseModel, Field


class CheckpointStatus(BaseModel):
    path: str
    exists: bool
    description: str


class HealthResponse(BaseModel):
    status: str = Field(..., description="ok | degraded | fail")
    version: str
    cuda_available: bool
    cuda_device_count: int
    dlib_predictor_exists: bool
    dlib_predictor_path: str
    checkpoint_root: str
    weight_profile: str = Field(..., description="official | custom")
    scratch_detection_source: str = Field(..., description="official | custom")
    global_restoration_source: str = Field(
        ..., description="official | self_trained | mixed（custom 模式下 Global 权重来源）"
    )
    missing_checkpoints: list[CheckpointStatus] = Field(default_factory=list)


class RestoreResponse(BaseModel):
    job_id: str
    success: bool
    final_output: str | None = None
    stage_outputs: dict[str, str] = Field(default_factory=dict)
    error_message: str | None = None
