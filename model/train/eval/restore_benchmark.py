"""端到端 restore 标杆图评估：official vs custom 全流程对比。"""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from model.core.io import ensure_dir, list_images
from model.core.settings import get_settings
from model.pipeline.config import RestoreOptions
from model.pipeline.orchestrator import restore
from model.train.eval.metrics import aggregate_metrics, psnr, ssim_rgb
from model.train.eval.viz import load_rgb, save_compare_row, save_metrics_json


def _resolve_gt_path(gt_dir: Path | None, stem: str) -> Path | None:
    if gt_dir is None:
        return None
    for ext in (".png", ".jpg", ".jpeg"):
        p = gt_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def _align_gt(gt_rgb: np.ndarray, restored_rgb: np.ndarray) -> np.ndarray:
    if gt_rgb.shape[:2] == restored_rgb.shape[:2]:
        return gt_rgb
    return np.array(
        Image.fromarray(gt_rgb).resize(
            (restored_rgb.shape[1], restored_rgb.shape[0]), Image.BICUBIC
        )
    )


def run_restore_benchmark(
    image_dir: Path,
    out_dir: Path,
    *,
    with_scratch: bool = True,
    hr: bool = False,
    gpu_id: str = "0",
    gt_dir: Path | None = None,
    max_images: int = 0,
) -> dict:
    """对每张标杆图跑两遍 restore（official / custom），保存对比图与 PSNR/SSIM（有 GT 时）。"""
    image_dir = Path(image_dir).resolve()
    out_dir = ensure_dir(out_dir)
    compare_dir = ensure_dir(out_dir / "compare")
    work_root = ensure_dir(out_dir / "_work")
    gt_dir = Path(gt_dir).resolve() if gt_dir else None

    images = list_images(image_dir)
    if max_images > 0:
        images = images[:max_images]
    if not images:
        raise RuntimeError(f"未在 {image_dir} 找到图片")

    records = []

    for image_path in images:
        input_rgb = load_rgb(image_path)
        panels = [input_rgb]
        labels = ["原图"]
        row: dict = {"image": image_path.name, "official_success": False, "custom_success": False}
        gt_path = _resolve_gt_path(gt_dir, image_path.stem)
        gt_rgb = load_rgb(gt_path) if gt_path else None

        for profile in ("official", "custom"):
            os.environ["MODEL_WEIGHT_PROFILE"] = profile
            get_settings.cache_clear()

            job_id = str(uuid.uuid4())
            work_dir = work_root / profile / image_path.stem
            if work_dir.exists():
                shutil.rmtree(work_dir)
            work_dir.mkdir(parents=True)

            result = restore(
                job_id=job_id,
                input_path=image_path,
                work_dir=work_dir,
                options=RestoreOptions(
                    with_scratch=with_scratch,
                    hr=hr,
                    gpu_id=gpu_id,
                ),
            )
            row[f"{profile}_success"] = result.success
            if result.error_message:
                row[f"{profile}_error"] = result.error_message

            if result.success and result.final_output and Path(result.final_output).is_file():
                restored = load_rgb(Path(result.final_output))
                panels.append(restored)
                labels.append(f"{profile} 全流程")
                if gt_rgb is not None:
                    gt_aligned = _align_gt(gt_rgb, restored)
                    row[f"{profile}_psnr"] = psnr(restored, gt_aligned)
                    row[f"{profile}_ssim"] = ssim_rgb(restored, gt_aligned)
            else:
                panels.append(input_rgb)
                labels.append(f"{profile} 失败")

        if gt_rgb is not None and row.get("official_psnr") is not None and row.get("custom_psnr") is not None:
            row["delta_psnr"] = row["custom_psnr"] - row["official_psnr"]
            row["delta_ssim"] = row["custom_ssim"] - row["official_ssim"]

        title = image_path.name
        if row.get("custom_psnr") is not None:
            title = (
                f"{image_path.name} | custom PSNR={row['custom_psnr']:.2f}dB "
                f"SSIM={row['custom_ssim']:.3f}"
            )

        save_compare_row(
            compare_dir / f"{image_path.stem}.png",
            panels=panels,
            labels=labels,
            title=title,
        )
        records.append(row)

    get_settings.cache_clear()
    summary = {
        "num_images": len(records),
        "with_scratch": with_scratch,
        "hr": hr,
        "official_ok": sum(1 for r in records if r.get("official_success")),
        "custom_ok": sum(1 for r in records if r.get("custom_success")),
    }
    if any("custom_psnr" in r for r in records):
        avg_custom = aggregate_metrics(
            [{"psnr": r["custom_psnr"], "ssim": r["custom_ssim"]} for r in records if "custom_psnr" in r]
        )
        avg_official = aggregate_metrics(
            [{"psnr": r["official_psnr"], "ssim": r["official_ssim"]} for r in records if "official_psnr" in r]
        )
        summary["custom_psnr"] = avg_custom.get("psnr")
        summary["custom_ssim"] = avg_custom.get("ssim")
        summary["official_psnr"] = avg_official.get("psnr")
        summary["official_ssim"] = avg_official.get("ssim")
        if summary.get("custom_psnr") is not None and summary.get("official_psnr") is not None:
            summary["delta_psnr"] = summary["custom_psnr"] - summary["official_psnr"]
            summary["delta_ssim"] = summary["custom_ssim"] - summary["official_ssim"]
    else:
        summary["note"] = "未提供 gt_dir，无 PSNR/SSIM；仅生成对比图"

    save_metrics_json({"summary": summary, "per_image": records}, out_dir / "metrics.json")
    return summary
