"""应用配置。优先级：环境变量 > 代码默认值。

权重布局：
  checkpoints/official/           — Microsoft 官方预训练权重（Global + 人脸 + 官方划痕）
  checkpoints/global/restoration/ — 自训 Global VAE + mapping
  checkpoints/custom/             — 自训划痕 UNet

MODEL_WEIGHT_PROFILE=official | custom
  official：全部使用 official/
  custom：Global 优先 checkpoints/global/restoration/（缺失则回退 official）；
          划痕 UNet 优先 custom/global/detection/FT_Epoch_latest.pt；
          人脸始终 official/
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# model 包根目录（…/reminiscence/model）
_MODEL_ROOT = Path(__file__).resolve().parents[1]

SCRATCH_DETECTION_REL = "global/detection/FT_Epoch_latest.pt"
GLOBAL_RESTORATION_PREFIX = "global/restoration/"
SELF_TRAINED_GLOBAL_RESTORATION_DIR = _MODEL_ROOT / "checkpoints" / "global" / "restoration"


@dataclass(frozen=True)
class CheckpointSpec:
    """推理所需的 checkpoint 文件或目录。"""

    relative_path: str
    description: str
    required_for: frozenset[str] = frozenset({"quality", "scratch", "hr"})


# 推理模式：quality（默认）、scratch（--with_scratch）、hr（--with_scratch --HR）
_ALL = frozenset({"quality", "scratch", "hr"})

CHECKPOINT_SPECS: tuple[CheckpointSpec, ...] = (
    CheckpointSpec(
        "global/restoration/VAE_A_quality",
        "Global VAE 编解码器 — 干净域",
        _ALL,
    ),
    CheckpointSpec(
        "global/restoration/VAE_B_quality",
        "Global VAE — 质量修复分支",
        frozenset({"quality"}),
    ),
    CheckpointSpec(
        "global/restoration/mapping_quality",
        "潜空间映射 — 质量修复",
        frozenset({"quality"}),
    ),
    CheckpointSpec(
        "global/restoration/VAE_B_scratch",
        "Global VAE — 划痕修复分支",
        frozenset({"scratch", "hr"}),
    ),
    CheckpointSpec(
        "global/restoration/mapping_scratch",
        "潜空间映射 — 划痕修复",
        frozenset({"scratch"}),
    ),
    CheckpointSpec(
        "global/restoration/mapping_Patch_Attention",
        "Patch Attention 映射 — 划痕 + 高分辨率",
        frozenset({"hr"}),
    ),
    CheckpointSpec(
        SCRATCH_DETECTION_REL,
        "划痕检测 UNet",
        frozenset({"scratch", "hr"}),
    ),
    CheckpointSpec(
        "face/Setting_9_epoch_100",
        "人脸增强 SPADE 模型（256）",
        frozenset({"quality", "scratch"}),
    ),
    CheckpointSpec(
        "face/FaceSR_512",
        "人脸增强 SPADE 模型（512 高分辨率）",
        frozenset({"hr"}),
    ),
)


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    return Path(raw).expanduser().resolve() if raw else default.resolve()


def _detect_official_root() -> Path:
    """优先 checkpoints/official/；若不存在则回退旧版扁平 checkpoints/。"""
    explicit = os.getenv("MODEL_CHECKPOINT_OFFICIAL_ROOT")
    if explicit:
        return Path(explicit).expanduser().resolve()

    official = (_MODEL_ROOT / "checkpoints" / "official").resolve()
    if official.is_dir() and any(official.iterdir()):
        return official

    legacy = (_MODEL_ROOT / "checkpoints").resolve()
    if (legacy / "global").is_dir() or (legacy / "face").is_dir():
        return legacy

    return official


@dataclass(frozen=True)
class Settings:
    """模型服务运行时配置。"""

    official_checkpoint_root: Path
    custom_checkpoint_root: Path
    weight_profile: str = "official"
    default_gpu: str = "0"
    dlib_predictor_path: Path = field(
        default_factory=lambda: Path.home()
        / ".dlib"
        / "shape_predictor_68_face_landmarks.dat"
    )
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"
    # 划痕修复 NL+Res：8GB 卡建议 640（1024 仍可能 OOM）；0=不限制
    global_restore_max_side: int = 640

    @property
    def checkpoint_root(self) -> Path:
        """兼容旧代码：指向 official 权重根目录。"""
        return self.official_checkpoint_root

    def face_checkpoints_dir(self) -> Path:
        """人脸权重目录（始终 official，不随 custom 切换）。"""
        return (self.official_checkpoint_root / "face").resolve()

    def resolve_checkpoint(self, relative: str) -> Path:
        rel = relative.replace("\\", "/")
        if self.weight_profile == "custom":
            if rel == SCRATCH_DETECTION_REL:
                custom_path = (self.custom_checkpoint_root / rel).resolve()
                if custom_path.is_file():
                    return custom_path
            if rel.startswith(GLOBAL_RESTORATION_PREFIX):
                name = rel[len(GLOBAL_RESTORATION_PREFIX) :]
                self_path = (SELF_TRAINED_GLOBAL_RESTORATION_DIR / name).resolve()
                if self_path.exists():
                    return self_path
        return (self.official_checkpoint_root / rel).resolve()

    def global_restoration_source(self) -> str:
        """custom 模式下 Global 权重实际来源（official | self_trained | mixed）。"""
        if self.weight_profile != "custom":
            return "official"
        quality_names = ("VAE_A_quality", "VAE_B_quality", "mapping_quality")
        scratch_names = ("VAE_B_scratch", "mapping_scratch", "mapping_Patch_Attention")
        quality_hits = sum(
            1 for name in quality_names if (SELF_TRAINED_GLOBAL_RESTORATION_DIR / name).exists()
        )
        scratch_hits = sum(
            1 for name in scratch_names if (SELF_TRAINED_GLOBAL_RESTORATION_DIR / name).exists()
        )
        if quality_hits == len(quality_names) and scratch_hits == 0:
            return "self_trained"
        if quality_hits > 0 or scratch_hits > 0:
            return "mixed"
        return "official"

    def scratch_detection_source(self) -> str:
        """当前划痕 UNet 实际使用的权重来源（official | custom）。"""
        if self.weight_profile != "custom":
            return "official"
        custom_path = (self.custom_checkpoint_root / SCRATCH_DETECTION_REL).resolve()
        return "custom" if custom_path.is_file() else "official"

    def checkpoints_for_mode(
        self, *, with_scratch: bool = False, hr: bool = False
    ) -> tuple[CheckpointSpec, ...]:
        modes: set[str] = {"quality"}
        if with_scratch:
            modes.add("scratch")
        if hr:
            modes.add("hr")
        return tuple(
            spec
            for spec in CHECKPOINT_SPECS
            if spec.required_for & modes
        )

    def missing_checkpoints(
        self, *, with_scratch: bool = False, hr: bool = False
    ) -> list[tuple[str, Path]]:
        missing: list[tuple[str, Path]] = []
        for spec in self.checkpoints_for_mode(with_scratch=with_scratch, hr=hr):
            path = self.resolve_checkpoint(spec.relative_path)
            if not path.exists():
                missing.append((spec.relative_path, path))
        return missing


@lru_cache
def get_settings() -> Settings:
    profile = os.getenv("MODEL_WEIGHT_PROFILE", "official").strip().lower()
    if profile not in ("official", "custom"):
        profile = "official"

    official_root = _detect_official_root()
    custom_root = _env_path(
        "MODEL_CHECKPOINT_CUSTOM_ROOT",
        _MODEL_ROOT / "checkpoints" / "custom",
    )
    dlib_default = Path.home() / ".dlib" / "shape_predictor_68_face_landmarks.dat"
    return Settings(
        official_checkpoint_root=official_root,
        custom_checkpoint_root=custom_root,
        weight_profile=profile,
        default_gpu=os.getenv("MODEL_GPU", "0"),
        dlib_predictor_path=_env_path("DLIB_PREDICTOR_PATH", dlib_default),
        api_host=os.getenv("MODEL_API_HOST", "0.0.0.0"),
        api_port=int(os.getenv("MODEL_API_PORT", "8000")),
        log_level=os.getenv("MODEL_LOG_LEVEL", "INFO"),
        global_restore_max_side=int(os.getenv("GLOBAL_RESTORE_MAX_SIDE", "640")),
    )
