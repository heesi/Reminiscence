"""划痕检测推理（由 Global/detection.py 迁移）。

每张图：resize → UNet 推理 → 阈值 0.4 二值化 mask。
权重按请求加载（体量小）；global_restore / face_enhance 侧另有进程内缓存。
"""

from __future__ import annotations

import gc
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision as tv
from PIL import Image, ImageFile

from model.core.io import ensure_dir, list_images
from model.stages.scratch_detect.models import networks

warnings.filterwarnings("ignore", category=UserWarning)
ImageFile.LOAD_TRUNCATED_IMAGES = True


def _release_cuda_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _data_transforms(img: Image.Image, full_size: str, method=Image.BICUBIC) -> Image.Image:
    if full_size == "full_size":
        ow, oh = img.size
        h = int(round(oh / 16) * 16)
        w = int(round(ow / 16) * 16)
        if (h == oh) and (w == ow):
            return img
        return img.resize((w, h), method)

    if full_size == "scale_256":
        ow, oh = img.size
        pw, ph = ow, oh
        if ow < oh:
            ow = 256
            oh = ph / pw * 256
        else:
            oh = 256
            ow = pw / ph * 256
        h = int(round(oh / 16) * 16)
        w = int(round(ow / 16) * 16)
        if (h == ph) and (w == pw):
            return img
        return img.resize((w, h), method)

    raise ValueError(f"未知 input_size: {full_size}")


def _scale_tensor(img_tensor: torch.Tensor, default_scale: int = 256) -> torch.Tensor:
    _, _, w, h = img_tensor.shape
    if w < h:
        ow = default_scale
        oh = h / w * default_scale
    else:
        oh = default_scale
        ow = w / h * default_scale
    oh = int(round(oh / 16) * 16)
    ow = int(round(ow / 16) * 16)
    return F.interpolate(img_tensor, [ow, oh], mode="bilinear")


def run_scratch_detect(
    test_path: Path,
    output_dir: Path,
    gpu_id: str,
    checkpoint_path: Path,
    input_size: str = "full_size",
) -> tuple[Path, Path]:
    """运行划痕 UNet，返回 (input_dir, mask_dir)。"""
    test_root = Path(test_path).resolve()
    save_url = ensure_dir(output_dir)
    input_dir = ensure_dir(save_url / "input")
    mask_dir = ensure_dir(save_url / "mask")

    device_id = int(gpu_id.split(",")[0].strip())
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")

    # 每次调用 load 权重；检测模型较小，暂未做跨请求缓存
    model = networks.UNet(
        in_channels=1,
        out_channels=1,
        depth=4,
        conv_num=2,
        wf=6,
        padding=True,
        batch_norm=True,
        up_mode="upsample",
        with_tanh=False,
        sync_bn=True,
        antialiasing=True,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    images = list_images(test_root)
    if not images:
        images = [test_root] if test_root.is_file() else []

    for image_path in images:
        scratch_image = Image.open(image_path).convert("RGB")
        transformed = _data_transforms(scratch_image, input_size)
        gray = tv.transforms.ToTensor()(transformed.convert("L"))
        gray = tv.transforms.Normalize([0.5], [0.5])(gray)
        gray = torch.unsqueeze(gray, 0)
        _, _, ow, oh = gray.shape
        scaled = _scale_tensor(gray).to(device)

        with torch.no_grad():
            prob = torch.sigmoid(model(scaled))
        prob = F.interpolate(prob.cpu(), [ow, oh], mode="nearest")

        out_name = image_path.stem + ".png"
        # 0.4 为原项目默认阈值
        tv.utils.save_image(
            (prob >= 0.4).float(),
            mask_dir / out_name,
            nrow=1,
            padding=0,
            normalize=True,
        )
        transformed.save(input_dir / out_name)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del model
    _release_cuda_memory()
    return input_dir, mask_dir
