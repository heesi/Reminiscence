"""在干净灰度图上合成随机划痕，生成 (scratched_image, mask) 训练对。"""

from __future__ import annotations

import random

import cv2
import numpy as np


def _draw_scratch_line(
    mask: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    width: int,
) -> None:
    cv2.line(mask, (x0, y0), (x1, y1), color=255, thickness=width, lineType=cv2.LINE_AA)


def _draw_scratch_curve(mask: np.ndarray, width: int) -> None:
    h, w = mask.shape
    pts = []
    n = random.randint(3, 6)
    for _ in range(n):
        pts.append((random.randint(0, w - 1), random.randint(0, h - 1)))
    for i in range(len(pts) - 1):
        _draw_scratch_line(mask, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], width)


def synthesize_scratches(
    gray: np.ndarray,
    *,
    min_scratches: int = 2,
    max_scratches: int = 12,
    min_width: int = 1,
    max_width: int = 3,
    bright_prob: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """在 uint8 灰度图 (H,W) 上合成划痕，返回 (scratched_gray, binary_mask 0/1)。"""
    if gray.ndim != 2:
        raise ValueError("gray must be 2D uint8")
    h, w = gray.shape
    mask = np.zeros((h, w), dtype=np.uint8)

    count = random.randint(min_scratches, max_scratches)
    for _ in range(count):
        width = random.randint(min_width, max_width)
        if random.random() < 0.5:
            x0, y0 = random.randint(0, w - 1), random.randint(0, h - 1)
            x1, y1 = random.randint(0, w - 1), random.randint(0, h - 1)
            _draw_scratch_line(mask, x0, y0, x1, y1, width)
        else:
            _draw_scratch_curve(mask, width)

    if mask.max() == 0:
        cx, cy = w // 2, h // 2
        _draw_scratch_line(mask, cx - 40, cy, cx + 40, cy, max(1, min_width))

    binary = (mask > 0).astype(np.float32)
    scratched = gray.astype(np.float32)
    if random.random() < bright_prob:
        scratched[mask > 0] = 255.0
    else:
        scratched[mask > 0] = 0.0

    # 轻微模糊使边缘更接近真实扫描线
    if random.random() < 0.3:
        k = random.choice([3, 5])
        scratched = cv2.GaussianBlur(scratched, (k, k), 0)
        scratched = np.clip(scratched, 0, 255)

    return scratched.astype(np.uint8), binary
