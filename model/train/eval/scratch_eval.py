"""划痕检测 UNet 离线评估。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from model.core.io import list_images
from model.core.settings import get_settings
from model.train.eval.metrics import aggregate_metrics, binary_mask_metrics
from model.train.eval.scratch_inference import (
    deterministic_synth_gt,
    load_gt_mask,
    load_scratch_model,
    predict_scratch_mask,
)
from model.train.eval.viz import save_compare_row, save_metrics_json, save_scratch_sample


@dataclass
class ScratchEvalResult:
    metrics: dict[str, float]
    per_image: list[dict]
    out_dir: Path


def _resolve_mask_path(image_path: Path, mask_dir: Path | None) -> Path | None:
    if mask_dir is None:
        return None
    for ext in (".png", ".jpg", ".jpeg", ".bmp"):
        p = mask_dir / f"{image_path.stem}{ext}"
        if p.is_file():
            return p
    return None


def evaluate_scratch_checkpoint(
    checkpoint_path: Path,
    image_dir: Path,
    out_dir: Path,
    *,
    mask_dir: Path | None = None,
    gpu_id: str = "0",
    threshold: float = 0.4,
    use_synth_gt: bool = True,
    crop_size: int = 256,
    tag: str = "model",
    max_images: int = 0,
) -> ScratchEvalResult:
    """评估单个 checkpoint，产出 metrics.json + 每张对比图。"""
    device_id = int(gpu_id.split(",")[0].strip())
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")

    checkpoint_path = Path(checkpoint_path).resolve()
    image_dir = Path(image_dir).resolve()
    out_dir = Path(out_dir).resolve() / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_scratch_model(checkpoint_path, device)
    images = list_images(image_dir)
    if max_images > 0:
        images = images[:max_images]
    if not images:
        raise RuntimeError(f"未在 {image_dir} 找到评估图片")

    rows: list[dict[str, float]] = []
    per_image: list[dict] = []

    for image_path in images:
        gt_path = _resolve_mask_path(image_path, mask_dir)
        if gt_path is not None:
            input_rgb, pred_mask = predict_scratch_mask(
                model, image_path, device, threshold=threshold
            )
            gt_mask = load_gt_mask(gt_path, (input_rgb.shape[1], input_rgb.shape[0]))
        elif use_synth_gt:
            input_rgb, scratched_rgb, gt_mask = deterministic_synth_gt(image_path, crop_size=crop_size)
            # 对合成图推理：写临时逻辑 — 用 scratched 灰度图路径等价推理
            tmp_path = out_dir / f"_tmp_{image_path.stem}.png"
            from PIL import Image

            Image.fromarray(scratched_rgb).save(tmp_path)
            infer_rgb, pred_mask = predict_scratch_mask(model, tmp_path, device, threshold=threshold)
            tmp_path.unlink(missing_ok=True)
            input_rgb = infer_rgb
        else:
            raise RuntimeError(
                f"{image_path.name}: 无 GT mask 且未启用 --synth_gt，请提供 masks/ 或加 --synth_gt"
            )

        m = binary_mask_metrics(pred_mask, gt_mask, threshold=0.5)
        m["image"] = image_path.name
        rows.append({k: v for k, v in m.items() if k != "image"})
        per_image.append(m)

        save_scratch_sample(
            out_dir / f"{image_path.stem}.png",
            input_rgb=input_rgb,
            gt_mask=gt_mask,
            pred_mask=pred_mask,
            title=(
                f"{tag} | IoU={m['iou']:.3f} "
                f"PSNR={m['psnr']:.2f}dB SSIM={m['ssim']:.3f}"
            ),
        )

    summary = aggregate_metrics(rows)
    summary["checkpoint"] = str(checkpoint_path)
    summary["tag"] = tag
    summary["num_images"] = len(images)
    summary["threshold"] = threshold
    save_metrics_json({"summary": summary, "per_image": per_image}, out_dir / "metrics.json")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return ScratchEvalResult(metrics=summary, per_image=per_image, out_dir=out_dir)


def compare_scratch_checkpoints(
    custom_ckpt: Path,
    official_ckpt: Path,
    image_dir: Path,
    out_dir: Path,
    **kwargs,
) -> dict:
    """评估 custom + official，并生成并排 mask 对比图。"""
    out_dir = Path(out_dir).resolve()
    custom = evaluate_scratch_checkpoint(custom_ckpt, image_dir, out_dir, tag="custom", **kwargs)
    official = evaluate_scratch_checkpoint(official_ckpt, image_dir, out_dir, tag="official", **kwargs)

    compare_dir = out_dir / "vs_official"
    compare_dir.mkdir(parents=True, exist_ok=True)

    device_id = int(kwargs.get("gpu_id", "0").split(",")[0].strip())
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    model_c = load_scratch_model(Path(custom_ckpt), device)
    model_o = load_scratch_model(Path(official_ckpt), device)

    images = list_images(Path(image_dir))
    max_images = kwargs.get("max_images", 0)
    if max_images > 0:
        images = images[:max_images]

    for image_path in images:
        input_rgb, pred_c = predict_scratch_mask(model_c, image_path, device)
        _, pred_o = predict_scratch_mask(model_o, image_path, device)
        save_compare_row(
            compare_dir / f"{image_path.stem}.png",
            panels=[
                input_rgb,
                np.stack([(pred_o * 255).astype(np.uint8)] * 3, axis=-1),
                np.stack([(pred_c * 255).astype(np.uint8)] * 3, axis=-1),
            ],
            labels=["输入", "official mask", "custom mask"],
            title=image_path.name,
        )

    del model_c, model_o
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    combined = {
        "custom": custom.metrics,
        "official": official.metrics,
        "delta_iou": custom.metrics.get("iou", 0) - official.metrics.get("iou", 0),
        "delta_psnr": custom.metrics.get("psnr", 0) - official.metrics.get("psnr", 0),
        "delta_ssim": custom.metrics.get("ssim", 0) - official.metrics.get("ssim", 0),
    }
    save_metrics_json(combined, out_dir / "compare_metrics.json")
    return combined


def default_official_scratch_ckpt() -> Path:
    settings = get_settings()
    return settings.resolve_checkpoint("global/detection/FT_Epoch_latest.pt")
