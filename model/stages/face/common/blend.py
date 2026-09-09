"""人脸回贴混合公共函数（由 Face_Detection/align_warp 提取）。"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.transform import warp


def calculate_cdf(histogram: np.ndarray) -> np.ndarray:
    cdf = histogram.cumsum()
    return cdf / float(cdf.max())


def calculate_lookup(src_cdf: np.ndarray, ref_cdf: np.ndarray) -> np.ndarray:
    lookup_table = np.zeros(256)
    lookup_val = 0
    for src_pixel in range(len(src_cdf)):
        for ref_pixel in range(len(ref_cdf)):
            if ref_cdf[ref_pixel] >= src_cdf[src_pixel]:
                lookup_table[src_pixel] = ref_pixel
                break
    return lookup_table


def match_histograms(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    matched = np.zeros(source.shape, dtype=source.dtype)
    for channel in range(source.shape[-1]):
        src_hist, _ = np.histogram(source[..., channel].flatten(), 256, [0, 256])
        ref_hist, _ = np.histogram(reference[..., channel].flatten(), 256, [0, 256])
        lookup = calculate_lookup(calculate_cdf(src_hist), calculate_cdf(ref_hist))
        matched[..., channel] = lookup[source[..., channel]].astype(source.dtype)
    return matched


def blur_blending_cv2(src: np.ndarray, dst: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """与 Microsoft align_warp_back 一致：输入 0–255，输出 0–1。"""
    mask = mask.astype(np.float64)
    mask *= 255.0

    kernel = np.ones((9, 9), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=3)

    mask_blur = cv2.GaussianBlur(mask, (25, 25), 0)
    mask_blur /= 255.0

    blended = src * mask_blur + (1.0 - mask_blur) * dst
    blended /= 255.0
    return np.clip(blended, 0.0, 1.0)
