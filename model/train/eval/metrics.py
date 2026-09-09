"""分割与图像质量指标。"""

from __future__ import annotations

import numpy as np


def binary_mask_metrics(pred: np.ndarray, gt: np.ndarray, *, threshold: float = 0.5) -> dict[str, float]:
    """pred/gt: float 或 bool，形状 (H,W) 或 (1,H,W)。"""
    p = np.asarray(pred).squeeze().astype(np.float32)
    g = np.asarray(gt).squeeze().astype(np.float32)
    p_bin = p >= threshold
    g_bin = g >= threshold

    inter = np.logical_and(p_bin, g_bin).sum()
    union = np.logical_or(p_bin, g_bin).sum()
    pred_sum = p_bin.sum()
    gt_sum = g_bin.sum()

    iou = float(inter / union) if union > 0 else (1.0 if pred_sum == 0 and gt_sum == 0 else 0.0)
    precision = float(inter / pred_sum) if pred_sum > 0 else (1.0 if gt_sum == 0 else 0.0)
    recall = float(inter / gt_sum) if gt_sum > 0 else (1.0 if pred_sum == 0 else 0.0)
    f1 = (
        float(2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    out = {
        "iou": iou,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "pred_area_ratio": float(pred_sum / p_bin.size),
        "gt_area_ratio": float(gt_sum / g_bin.size),
    }
    out.update(mask_psnr_ssim(pred, gt, threshold=threshold))
    return out


def mask_psnr_ssim(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    """将二值 mask 视为灰度图计算 PSNR / SSIM（0–255）。"""
    p = (np.asarray(pred).squeeze() >= threshold).astype(np.uint8) * 255
    g = (np.asarray(gt).squeeze() >= threshold).astype(np.uint8) * 255
    return {"psnr": psnr(p, g), "ssim": ssim_rgb(p, g)}


def aggregate_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    """RGB uint8 或 float [0,255]。"""
    p = np.asarray(pred).astype(np.float64)
    g = np.asarray(gt).astype(np.float64)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {g.shape}")
    mse = np.mean((p - g) ** 2)
    if mse <= 1e-10:
        return 99.0
    return float(20 * np.log10(255.0 / np.sqrt(mse)))


def ssim_rgb(pred: np.ndarray, gt: np.ndarray) -> float:
    """多通道 SSIM 均值（skimage）。"""
    from skimage.metrics import structural_similarity

    p = np.asarray(pred)
    g = np.asarray(gt)
    if p.ndim == 2:
        return float(structural_similarity(p, g, data_range=255))
    scores = []
    for c in range(p.shape[-1]):
        scores.append(structural_similarity(p[..., c], g[..., c], data_range=255))
    return float(np.mean(scores))
