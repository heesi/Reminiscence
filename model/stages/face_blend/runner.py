"""人脸回贴融合（由 align_warp_back_multiple_dlib*.py 迁移）。

流程：检测 → 对齐 → 读增强脸 → 直方图匹配 → 逆仿射 → 羽化 mask 融合。
replace 缺失时退化为原 crop，保证单脸失败不拖垮整图。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.transform import warp

from model.core.io import ensure_dir, list_images, save_rgb_image
from model.stages.face.common.blend import blur_blending_cv2, match_histograms
from model.stages.face.common.landmarks import compute_transformation_matrix, search
from model.stages.face_detect.dlib_loader import get_face_detector, get_landmark_predictor


def run_face_blend(
    origin_dir: Path,
    replace_dir: Path,
    save_dir: Path,
    hr: bool = False,
) -> Path:
    origin_dir = Path(origin_dir).resolve()
    replace_dir = Path(replace_dir).resolve()
    save_dir = ensure_dir(save_dir)
    face_size = 512 if hr else 256

    face_detector = get_face_detector()
    landmark_locator = get_landmark_predictor()

    for image_path in list_images(origin_dir):
        pil_img = Image.open(image_path).convert("RGB")
        origin_width, origin_height = pil_img.size
        image = np.array(pil_img)
        faces = face_detector(image)
        if len(faces) == 0:
            save_rgb_image(save_dir / image_path.name, image)
            continue

        blended = image
        for face_id, current_face in enumerate(faces):
            face_landmarks = landmark_locator(image, current_face)
            current_fl = search(face_landmarks)

            forward_mask = np.ones_like(image, dtype=np.uint8)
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
                preserve_range=True,
            )
            forward_mask = warp(
                forward_mask,
                affine,
                output_shape=(face_size, face_size, 3),
                order=0,
                preserve_range=True,
            )

            face_name = f"{image_path.stem}_{face_id + 1}.png"
            replace_path = replace_dir / face_name
            if replace_path.exists():
                cur_face = np.array(Image.open(replace_path).convert("RGB"))
            else:
                cur_face = aligned_face

            a_bgr = cv2.cvtColor(aligned_face.astype("uint8"), cv2.COLOR_RGB2BGR)
            b_bgr = cv2.cvtColor(cur_face.astype("uint8"), cv2.COLOR_RGB2BGR)
            b_bgr = match_histograms(b_bgr, a_bgr)
            cur_face = cv2.cvtColor(b_bgr.astype("uint8"), cv2.COLOR_BGR2RGB)

            # 逆仿射贴回全图坐标系
            warped_back = warp(
                cur_face,
                affine.inverse,
                output_shape=(origin_height, origin_width, 3),
                order=3,
                preserve_range=True,
            )
            backward_mask = warp(
                forward_mask,
                affine.inverse,
                output_shape=(origin_height, origin_width, 3),
                order=0,
                preserve_range=True,
            )
            blended = blur_blending_cv2(warped_back, blended, backward_mask)
            blended *= 255.0

        save_rgb_image(save_dir / image_path.name, blended)

    return save_dir
