"""文件系统与图像 I/O 工具。

stage 模块统一通过 ensure_dir / list_images 操作磁盘；
copy_stage1_to_final 是无人脸时的兜底，与 orchestrator 里提前写 final 的逻辑配合。
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def ensure_dir(path: Path) -> Path:
    """创建目录（含父级），返回 resolve 后的路径。"""
    resolved = Path(path).resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def list_images(directory: Path) -> list[Path]:
    """列出目录中的图片文件，按文件名排序。"""
    root = Path(directory).resolve()
    if not root.is_dir():
        return []
    return sorted(
        p
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def copy_stage1_to_final(restored_image_dir: Path, final_output_dir: Path) -> None:
    """将 stage 1 结果复制到 final_output（无人脸时的兜底逻辑）。

    对应原 run.py 第 97–104 行。
    """
    src = Path(restored_image_dir).resolve()
    dst = ensure_dir(final_output_dir)
    for item in list_images(src):
        shutil.copy2(item, dst / item.name)


def clean_directory(directory: Path) -> None:
    """清空目录下所有内容（用于 predict 风格的临时目录清理）。"""
    root = Path(directory).resolve()
    if not root.exists():
        return
    for child in root.iterdir():
        if child.is_file() or child.is_symlink():
            child.unlink(missing_ok=True)
        elif child.is_dir():
            shutil.rmtree(child)


def save_rgb_image(path: Path, image: np.ndarray) -> None:
    """保存 RGB 图像（uint8 或 float），避免 Windows 上 skimage.io 与 PyTorch DLL 冲突。"""
    import cv2

    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        peak = float(arr.max()) if arr.size else 0.0
        if peak <= 1.0:
            arr = (np.clip(arr, 0, 1) * 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)
