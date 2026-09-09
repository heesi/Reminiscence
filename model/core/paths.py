"""工作目录与 artifacts 命名常量。

目录布局与原 run.py 的 output 结构兼容，便于对照旧结果。
stage 模块只应使用 ARTIFACT_* 键在 ctx 间传路径，不要硬编码字符串。
"""

from __future__ import annotations

# --- {work_dir}/ 下各 stage 输出目录 ---

STAGE1_OUTPUT = "stage_1_restore_output"
STAGE2_OUTPUT = "stage_2_detection_output"
STAGE3_OUTPUT = "stage_3_face_output"
FINAL_OUTPUT = "final_output"

# --- stage 1 内部子目录 ---

STAGE1_RESTORED_IMAGE = "restored_image"
STAGE1_INPUT_IMAGE = "input_image"
STAGE1_ORIGIN = "origin"
STAGE1_MASKS = "masks"
STAGE1_MASK_INPUT = "input"
STAGE1_MASK_MASK = "mask"

# --- stage 3 内部子目录 ---

STAGE3_EACH_IMG = "each_img"

# --- ctx.artifacts 标准键（跨 stage 传递） ---

ARTIFACT_SCRATCH_MASK_DIR = "scratch_mask_dir"
ARTIFACT_SCRATCH_INPUT_DIR = "scratch_input_dir"
ARTIFACT_RESTORED_IMAGE_DIR = "restored_image_dir"
ARTIFACT_FACE_CROP_DIR = "face_crop_dir"
ARTIFACT_FACE_ENHANCED_DIR = "face_enhanced_dir"
ARTIFACT_FINAL_OUTPUT_DIR = "final_output_dir"
