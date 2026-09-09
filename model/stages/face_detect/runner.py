"""人脸检测与裁剪（由 detect_all_dlib*.py 迁移）。

对 stage1 全图修复结果逐张检测；每人脸仿射对齐到 256/512 正方形并单独存盘。
命名规则：{原图stem}_{face序号}.png，与 face_blend 回贴时一一对应。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from skimage.transform import warp

from model.core.io import ensure_dir, list_images, save_rgb_image
from model.stages.face.common.landmarks import compute_transformation_matrix, search
from model.stages.face_detect.dlib_loader import get_face_detector, get_landmark_predictor


def run_face_detect(
    input_dir: Path,
    output_dir: Path,
    hr: bool = False,
) -> Path:
    """检测并对齐人脸，保存到 output_dir。"""
    input_dir = Path(input_dir).resolve()
    save_dir = ensure_dir(output_dir)
    face_size = 512 if hr else 256

    face_detector = get_face_detector()
    landmark_locator = get_landmark_predictor()

    images = list_images(input_dir)
    for image_path in images:
        pil_img = Image.open(image_path).convert("RGB")
        image = np.array(pil_img)
        faces = face_detector(image)
        if len(faces) == 0:
            print(f"Warning: no face in {image_path.name}")
            continue

        for face_id, current_face in enumerate(faces):
            face_landmarks = landmark_locator(image, current_face)
            current_fl = search(face_landmarks)
            affine = compute_transformation_matrix(
                image,
                current_fl,
                normalize=False,
                face_size=face_size,
                target_face_scale=1.3,
            )
            aligned_face = warp(
                image,
                affine,
                output_shape=(face_size, face_size, 3),
            )
            img_name = f"{image_path.stem}_{face_id + 1}.png"
            save_rgb_image(save_dir / img_name, aligned_face)

    return save_dir
