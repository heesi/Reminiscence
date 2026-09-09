"""人脸 landmarks 公共函数（由 Face_Detection 提取）。"""

from __future__ import annotations

import numpy as np
from skimage.transform import SimilarityTransform


def _similarity_from_points(src: np.ndarray, dst: np.ndarray) -> SimilarityTransform:
    """兼容 skimage <0.26（.estimate）与 >=0.26（.from_estimate）。"""
    if hasattr(SimilarityTransform, "from_estimate"):
        tform = SimilarityTransform.from_estimate(src, dst)
        if not tform:
            raise RuntimeError(f"SimilarityTransform estimation failed: {tform}")
        return tform
    affine = SimilarityTransform()
    if not affine.estimate(src, dst):
        raise RuntimeError("SimilarityTransform estimation failed")
    return affine


def standard_face_pts(face_size: int = 256) -> np.ndarray:
    pts = (
        np.array(
            [196.0, 226.0, 316.0, 226.0, 256.0, 286.0, 220.0, 360.4, 292.0, 360.4],
            np.float32,
        )
        / 256.0
        - 1.0
    )
    return np.reshape(pts, (5, 2))


def get_landmark(face_landmarks, idx: int) -> tuple[int, int]:
    part = face_landmarks.part(idx)
    return part.x, part.y


def search(face_landmarks) -> np.ndarray:
    x1, y1 = get_landmark(face_landmarks, 36)
    x2, y2 = get_landmark(face_landmarks, 39)
    x3, y3 = get_landmark(face_landmarks, 42)
    x4, y4 = get_landmark(face_landmarks, 45)
    x_nose, y_nose = get_landmark(face_landmarks, 30)
    x_left_mouth, y_left_mouth = get_landmark(face_landmarks, 48)
    x_right_mouth, y_right_mouth = get_landmark(face_landmarks, 54)

    x_left_eye = int((x1 + x2) / 2)
    y_left_eye = int((y1 + y2) / 2)
    x_right_eye = int((x3 + x4) / 2)
    y_right_eye = int((y3 + y4) / 2)

    return np.array(
        [
            [x_left_eye, y_left_eye],
            [x_right_eye, y_right_eye],
            [x_nose, y_nose],
            [x_left_mouth, y_left_mouth],
            [x_right_mouth, y_right_mouth],
        ]
    )


def compute_transformation_matrix(
    img: np.ndarray,
    landmark: np.ndarray,
    normalize: bool,
    face_size: int = 256,
    target_face_scale: float = 1.0,
) -> SimilarityTransform:
    std_pts = standard_face_pts(face_size)
    target_pts = (std_pts * target_face_scale + 1) / 2 * float(face_size)

    h, w, _ = img.shape
    if normalize:
        landmark = landmark.copy()
        landmark[:, 0] = landmark[:, 0] / h * 2 - 1.0
        landmark[:, 1] = landmark[:, 1] / w * 2 - 1.0

    return _similarity_from_points(target_pts, landmark)
