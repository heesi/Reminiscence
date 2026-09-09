"""修复流水线领域异常。"""


class ModelServiceError(Exception):
    """模型服务异常基类。"""


class StageError(ModelServiceError):
    """某个 pipeline stage 执行失败。"""

    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(f"[{stage}] {message}")


class CheckpointNotFoundError(ModelServiceError):
    """缺少必需的模型权重。"""

    def __init__(self, path: str) -> None:
        self.path = path
        super().__init__(f"Checkpoint 未找到: {path}")


class NoFaceDetectedWarning(Warning):
    """未检测到人脸；人脸增强/回贴 stage 可能跳过。"""
