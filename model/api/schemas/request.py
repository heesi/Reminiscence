"""Java 侧约定的修图请求体；路径须为调用方进程可访问的绝对路径。"""

from __future__ import annotations

from pydantic import BaseModel, Field


class RestoreRequest(BaseModel):
    job_id: str = Field(..., description="与 Web 任务 id 一致")
    input_path: str = Field(..., description="单图或目录的绝对路径")
    work_dir: str = Field(..., description="本任务工作目录，中间产物写在此处")
    with_scratch: bool = False
    hr: bool = False
    gpu_id: str = "0"
