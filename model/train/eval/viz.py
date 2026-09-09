"""评估结果可视化：拼图、曲线。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _to_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    if a.dtype != np.uint8:
        if a.max() <= 1.0:
            a = (a * 255.0).clip(0, 255)
        a = a.astype(np.uint8)
    return a


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    m = (np.asarray(mask).squeeze() >= 0.5).astype(np.uint8) * 255
    return np.stack([m, m, m], axis=-1)


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, *, color=(255, 0, 0), alpha: float = 0.45) -> np.ndarray:
    base = _to_uint8_rgb(rgb).astype(np.float32)
    m = (np.asarray(mask).squeeze() >= 0.5).astype(np.float32)[..., None]
    tint = np.zeros_like(base)
    tint[..., 0] = color[0]
    tint[..., 1] = color[1]
    tint[..., 2] = color[2]
    out = base * (1 - alpha * m) + tint * (alpha * m)
    return out.clip(0, 255).astype(np.uint8)


def save_row_grid(
    panels: list[np.ndarray],
    labels: list[str],
    out_path: Path,
    *,
    title: str | None = None,
) -> None:
    """横向拼图并保存 PNG。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imgs = [_to_uint8_rgb(p) for p in panels]
    h = max(im.shape[0] for im in imgs)
    w = max(im.shape[1] for im in imgs)
    resized = []
    for im in imgs:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[: im.shape[0], : im.shape[1]] = im
        resized.append(canvas)

    n = len(resized)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, im, lab in zip(axes, resized, labels):
        ax.imshow(im)
        ax.set_title(lab, fontsize=11)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def save_scratch_sample(
    out_path: Path,
    *,
    input_rgb: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    title: str | None = None,
) -> None:
    save_row_grid(
        [
            input_rgb,
            mask_to_rgb(gt_mask),
            mask_to_rgb(pred_mask),
            overlay_mask(input_rgb, pred_mask),
        ],
        ["输入", "GT mask", "预测 mask", "预测叠加"],
        out_path,
        title=title,
    )


def save_compare_row(
    out_path: Path,
    *,
    panels: list[np.ndarray],
    labels: list[str],
    title: str | None = None,
) -> None:
    save_row_grid(panels, labels, out_path, title=title)


def save_metrics_json(metrics: dict, out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def plot_scalar_history(
    history: dict[str, list[float]],
    out_path: Path,
    *,
    title: str = "Training metrics",
    x_map: dict[str, list[int]] | None = None,
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, values in history.items():
        if values:
            xs = (x_map or {}).get(name, list(range(1, len(values) + 1)))
            ax.plot(xs, values, marker="o", label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel("value")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def load_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))
