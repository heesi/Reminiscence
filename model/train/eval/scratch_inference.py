"""划痕 UNet 加载与推理（与 stages/scratch_detect/runner 一致）。"""

from __future__ import annotations

import model.train._omp_env  # noqa: F401

import hashlib
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision as tv
from PIL import Image

from model.train.scratch_detect.model_factory import build_scratch_unet
from model.train.scratch_detect.synthesize import synthesize_scratches


def load_scratch_model(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model = build_scratch_unet()
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _data_transforms_full(img: Image.Image, method=Image.BICUBIC) -> Image.Image:
    ow, oh = img.size
    h = int(round(oh / 16) * 16)
    w = int(round(ow / 16) * 16)
    if (h == oh) and (w == ow):
        return img
    return img.resize((w, h), method)


def _scale_tensor(img_tensor: torch.Tensor, default_scale: int = 256) -> torch.Tensor:
    _, _, w, h = img_tensor.shape
    if w < h:
        ow = default_scale
        oh = int(h / w * default_scale)
    else:
        oh = default_scale
        ow = int(w / h * default_scale)
    oh = int(round(oh / 16) * 16)
    ow = int(round(ow / 16) * 16)
    return F.interpolate(img_tensor, [ow, oh], mode="bilinear", align_corners=False)


@torch.no_grad()
def predict_scratch_mask(
    model: torch.nn.Module,
    image_path: Path,
    device: torch.device,
    *,
    threshold: float = 0.4,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (input_rgb uint8 HWC, pred_mask float HW 0/1)。"""
    rgb = Image.open(image_path).convert("RGB")
    transformed = _data_transforms_full(rgb)
    input_rgb = np.array(transformed)

    gray = tv.transforms.ToTensor()(transformed.convert("L"))
    gray = tv.transforms.Normalize([0.5], [0.5])(gray)
    gray = torch.unsqueeze(gray, 0)
    _, _, ow, oh = gray.shape
    scaled = _scale_tensor(gray.to(device))

    prob = torch.sigmoid(model(scaled))
    prob = F.interpolate(prob.cpu(), [ow, oh], mode="nearest")
    pred = (prob.squeeze().numpy() >= threshold).astype(np.float32)
    return input_rgb, pred


def deterministic_synth_gt(
    image_path: Path,
    *,
    crop_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """无人工 mask 时：固定种子在线合成 GT，返回 (input_rgb, scratched_gray_rgb, gt_mask)。"""
    seed = int(hashlib.md5(image_path.name.encode()).hexdigest()[:8], 16) % (2**31)
    py_rng_state = random.getstate()
    np_rng_state = np.random.get_state()

    random.seed(seed)
    np.random.seed(seed)

    rgb = Image.open(image_path).convert("RGB")
    w, h = rgb.size
    cs = crop_size
    if w > cs and h > cs:
        # 固定裁剪位置（由 seed 决定）
        x0 = seed % max(1, w - cs)
        y0 = (seed // 997) % max(1, h - cs)
        rgb = rgb.crop((x0, y0, x0 + cs, y0 + cs))
    else:
        rgb = rgb.resize((cs, cs), Image.BICUBIC)

    gray = np.array(rgb.convert("L"), dtype=np.uint8)
    scratched, mask = synthesize_scratches(gray)
    scratched_rgb = np.stack([scratched, scratched, scratched], axis=-1)

    random.setstate(py_rng_state)
    np.random.set_state(np_rng_state)
    return np.array(rgb), scratched_rgb, mask


def load_gt_mask(mask_path: Path, target_size: tuple[int, int]) -> np.ndarray:
    """读取 GT mask 并 resize 到 (W,H)。"""
    m = Image.open(mask_path).convert("L")
    if m.size != target_size:
        m = m.resize(target_size, Image.NEAREST)
    return (np.array(m) >= 128).astype(np.float32)
