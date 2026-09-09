"""Global 全图修复离线评估（质量 / 划痕分支）。"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from model.core.io import ensure_dir, list_images
from model.core.settings import Settings, get_settings
from model.stages.global_restore import runner as global_runner
from model.stages.global_restore.runner import run_quality_restore
from model.stages.scratch_detect import runner as scratch_runner
from model.train.eval.metrics import aggregate_metrics, psnr, ssim_rgb
from model.train.eval.viz import load_rgb, save_compare_row, save_metrics_json

_MODEL_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class GlobalCheckpointConfig:
    """显式指定 Global / 划痕权重路径，不依赖环境变量。"""

    global_restoration_dir: Path
    scratch_checkpoint: Path | None = None
    tag: str = "model"


def default_official_global_restoration_dir() -> Path:
    return (_MODEL_ROOT / "checkpoints" / "official" / "global" / "restoration").resolve()


def default_self_trained_global_restoration_dir() -> Path:
    return (_MODEL_ROOT / "checkpoints" / "global" / "restoration").resolve()


def default_official_scratch_checkpoint() -> Path:
    return (
        _MODEL_ROOT / "checkpoints" / "official" / "global" / "detection" / "FT_Epoch_latest.pt"
    ).resolve()


def default_self_trained_scratch_checkpoint() -> Path:
    return (
        _MODEL_ROOT / "checkpoints" / "custom" / "global" / "detection" / "FT_Epoch_latest.pt"
    ).resolve()


@dataclass
class GlobalEvalResult:
    metrics: dict[str, float]
    per_image: list[dict]
    out_dir: Path


def _find_output_image(restored_dir: Path, stem: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg"):
        p = restored_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    candidates = list(restored_dir.glob(f"{stem}*"))
    return candidates[0] if candidates else None


def _run_global_on_dir(
    settings: Settings,
    input_dir: Path,
    out_dir: Path,
    *,
    with_scratch: bool,
    hr: bool,
    gpu_id: str,
    global_restoration_dir: Path | None = None,
    scratch_checkpoint: Path | None = None,
) -> Path:
    out_dir = ensure_dir(out_dir)
    restoration_dir = (
        Path(global_restoration_dir).resolve()
        if global_restoration_dir
        else settings.resolve_checkpoint("global/restoration")
    )
    if with_scratch:
        mask_root = ensure_dir(out_dir / "masks")
        scratch_ckpt = (
            Path(scratch_checkpoint).resolve()
            if scratch_checkpoint
            else settings.resolve_checkpoint("global/detection/FT_Epoch_latest.pt")
        )
        scratch_input, scratch_mask = scratch_runner.run_scratch_detect(
            test_path=input_dir,
            output_dir=mask_root,
            gpu_id=gpu_id,
            checkpoint_path=scratch_ckpt,
            input_size="full_size",
        )
        return global_runner.run_scratch_restore(
            test_input=scratch_input,
            test_mask=scratch_mask,
            outputs_dir=out_dir,
            gpu_ids=gpu_id,
            hr=hr,
            settings=settings,
            global_restoration_dir=restoration_dir,
        )
    return global_runner.run_quality_restore(
        test_input=input_dir,
        outputs_dir=out_dir,
        gpu_ids=gpu_id,
        settings=settings,
        global_restoration_dir=restoration_dir,
    )


def _clear_global_model_cache() -> None:
    if hasattr(run_quality_restore, "_model_cache"):
        run_quality_restore._model_cache.clear()


def evaluate_global_restore(
    image_dir: Path,
    out_dir: Path,
    *,
    weight_profile: str = "official",
    with_scratch: bool = False,
    hr: bool = False,
    gpu_id: str = "0",
    gt_dir: Path | None = None,
    tag: str | None = None,
    max_images: int = 0,
) -> GlobalEvalResult:
    """对固定验证集跑 Global 修复，产出对比图与 PSNR/SSIM（有 GT 时）。"""
    import os

    image_dir = Path(image_dir).resolve()
    out_dir = Path(out_dir).resolve()
    tag = tag or weight_profile
    run_out = ensure_dir(out_dir / tag)

    os.environ["MODEL_WEIGHT_PROFILE"] = weight_profile
    get_settings.cache_clear()
    settings = get_settings()

    images = list_images(image_dir)
    if max_images > 0:
        images = images[:max_images]
    if not images:
        raise RuntimeError(f"未在 {image_dir} 找到图片")

    with tempfile.TemporaryDirectory(prefix="reminiscence_eval_") as tmp:
        tmp_in = Path(tmp) / "input"
        tmp_in.mkdir()
        for p in images:
            shutil.copy2(p, tmp_in / p.name)

        work = Path(tmp) / "work"
        restored_dir = _run_global_on_dir(
            settings,
            tmp_in,
            work,
            with_scratch=with_scratch,
            hr=hr,
            gpu_id=gpu_id,
        )

        rows: list[dict[str, float]] = []
        per_image: list[dict] = []
        samples_dir = ensure_dir(run_out / "samples")

        for src in images:
            stem = src.stem
            out_path = _find_output_image(restored_dir, stem)
            if out_path is None:
                continue

            input_rgb = load_rgb(src)
            restored_rgb = load_rgb(out_path)
            record: dict = {"image": src.name}

            gt_path = None
            if gt_dir:
                for ext in (".png", ".jpg", ".jpeg"):
                    cand = Path(gt_dir) / f"{stem}{ext}"
                    if cand.is_file():
                        gt_path = cand
                        break

            panels = [input_rgb, restored_rgb]
            labels = ["输入", f"{tag} 修复"]

            if gt_path is not None:
                gt_rgb = load_rgb(gt_path)
                if gt_rgb.shape[:2] != restored_rgb.shape[:2]:
                    from PIL import Image

                    gt_rgb = np.array(
                        Image.fromarray(gt_rgb).resize(
                            (restored_rgb.shape[1], restored_rgb.shape[0]), Image.BICUBIC
                        )
                    )
                panels.append(gt_rgb)
                labels.append("GT 参考")
                record["psnr"] = psnr(restored_rgb, gt_rgb)
                record["ssim"] = ssim_rgb(restored_rgb, gt_rgb)
                rows.append({"psnr": record["psnr"], "ssim": record["ssim"]})

            title = src.name
            if "psnr" in record and "ssim" in record:
                title = f"{src.name} | PSNR={record['psnr']:.2f}dB SSIM={record['ssim']:.3f}"
            save_compare_row(
                samples_dir / f"{stem}.png",
                panels=panels,
                labels=labels,
                title=title,
            )
            restored_only = ensure_dir(run_out / "restored")
            shutil.copy2(out_path, restored_only / out_path.name)
            per_image.append(record)

    summary = aggregate_metrics(rows) if rows else {}
    summary["weight_profile"] = weight_profile
    summary["with_scratch"] = with_scratch
    summary["hr"] = hr
    summary["num_images"] = len(per_image)
    summary["tag"] = tag
    if not rows:
        summary["note"] = "未提供 gt_dir，仅生成输入|修复对比图（无 PSNR/SSIM）"

    save_metrics_json({"summary": summary, "per_image": per_image}, run_out / "metrics.json")
    return GlobalEvalResult(metrics=summary, per_image=per_image, out_dir=run_out)


def evaluate_global_with_checkpoints(
    image_dir: Path,
    out_dir: Path,
    config: GlobalCheckpointConfig,
    *,
    with_scratch: bool = False,
    hr: bool = False,
    gpu_id: str = "0",
    gt_dir: Path | None = None,
    max_images: int = 0,
) -> GlobalEvalResult:
    """用显式 checkpoint 路径评估 Global，不修改环境变量。"""
    settings = get_settings()
    image_dir = Path(image_dir).resolve()
    out_dir = Path(out_dir).resolve()
    tag = config.tag
    run_out = ensure_dir(out_dir / tag)

    global_dir = Path(config.global_restoration_dir).resolve()
    if not global_dir.is_dir():
        raise FileNotFoundError(f"Global 权重目录不存在: {global_dir}")

    scratch_ckpt = None
    if with_scratch:
        if config.scratch_checkpoint is None:
            raise ValueError("with_scratch=True 时必须提供 scratch_checkpoint")
        scratch_ckpt = Path(config.scratch_checkpoint).resolve()
        if not scratch_ckpt.is_file():
            raise FileNotFoundError(f"划痕权重不存在: {scratch_ckpt}")

    images = list_images(image_dir)
    if max_images > 0:
        images = images[:max_images]
    if not images:
        raise RuntimeError(f"未在 {image_dir} 找到图片")

    _clear_global_model_cache()
    with tempfile.TemporaryDirectory(prefix="reminiscence_eval_") as tmp:
        tmp_in = Path(tmp) / "input"
        tmp_in.mkdir()
        for p in images:
            shutil.copy2(p, tmp_in / p.name)

        work = Path(tmp) / "work"
        restored_dir = _run_global_on_dir(
            settings,
            tmp_in,
            work,
            with_scratch=with_scratch,
            hr=hr,
            gpu_id=gpu_id,
            global_restoration_dir=global_dir,
            scratch_checkpoint=scratch_ckpt,
        )

        rows: list[dict[str, float]] = []
        per_image: list[dict] = []
        samples_dir = ensure_dir(run_out / "samples")

        for src in images:
            stem = src.stem
            out_path = _find_output_image(restored_dir, stem)
            if out_path is None:
                continue

            input_rgb = load_rgb(src)
            restored_rgb = load_rgb(out_path)
            record: dict = {"image": src.name}

            gt_path = None
            if gt_dir:
                for ext in (".png", ".jpg", ".jpeg"):
                    cand = Path(gt_dir) / f"{stem}{ext}"
                    if cand.is_file():
                        gt_path = cand
                        break

            panels = [input_rgb, restored_rgb]
            labels = ["输入", f"{tag} 修复"]

            if gt_path is not None:
                gt_rgb = load_rgb(gt_path)
                if gt_rgb.shape[:2] != restored_rgb.shape[:2]:
                    from PIL import Image

                    gt_rgb = np.array(
                        Image.fromarray(gt_rgb).resize(
                            (restored_rgb.shape[1], restored_rgb.shape[0]), Image.BICUBIC
                        )
                    )
                panels.append(gt_rgb)
                labels.append("GT 参考")
                record["psnr"] = psnr(restored_rgb, gt_rgb)
                record["ssim"] = ssim_rgb(restored_rgb, gt_rgb)
                rows.append({"psnr": record["psnr"], "ssim": record["ssim"]})

            title = src.name
            if "psnr" in record and "ssim" in record:
                title = f"{src.name} | PSNR={record['psnr']:.2f}dB SSIM={record['ssim']:.3f}"
            save_compare_row(
                samples_dir / f"{stem}.png",
                panels=panels,
                labels=labels,
                title=title,
            )
            restored_only = ensure_dir(run_out / "restored")
            shutil.copy2(out_path, restored_only / out_path.name)
            per_image.append(record)

    summary = aggregate_metrics(rows) if rows else {}
    summary["global_restoration_dir"] = str(global_dir)
    if scratch_ckpt is not None:
        summary["scratch_checkpoint"] = str(scratch_ckpt)
    summary["with_scratch"] = with_scratch
    summary["hr"] = hr
    summary["num_images"] = len(per_image)
    summary["tag"] = tag
    if not rows:
        summary["note"] = "未提供 gt_dir，仅生成输入|修复对比图（无 PSNR/SSIM）"

    save_metrics_json({"summary": summary, "per_image": per_image}, run_out / "metrics.json")
    _clear_global_model_cache()
    return GlobalEvalResult(metrics=summary, per_image=per_image, out_dir=run_out)


def compare_global_checkpoints(
    image_dir: Path,
    out_dir: Path,
    baseline: GlobalCheckpointConfig,
    candidate: GlobalCheckpointConfig,
    *,
    with_scratch: bool = False,
    hr: bool = False,
    gpu_id: str = "0",
    gt_dir: Path | None = None,
    max_images: int = 0,
) -> dict:
    """两组显式 checkpoint 并排对比，不修改环境变量。"""
    out_dir = Path(out_dir).resolve()
    baseline_result = evaluate_global_with_checkpoints(
        image_dir,
        out_dir,
        baseline,
        with_scratch=with_scratch,
        hr=hr,
        gpu_id=gpu_id,
        gt_dir=gt_dir,
        max_images=max_images,
    )
    candidate_result = evaluate_global_with_checkpoints(
        image_dir,
        out_dir,
        candidate,
        with_scratch=with_scratch,
        hr=hr,
        gpu_id=gpu_id,
        gt_dir=gt_dir,
        max_images=max_images,
    )

    compare_dir = ensure_dir(out_dir / "vs_baseline")
    images = list_images(Path(image_dir))
    if max_images > 0:
        images = images[:max_images]

    for src in images:
        stem = src.stem
        input_rgb = load_rgb(src)
        base_p = out_dir / baseline.tag / "restored"
        cand_p = out_dir / candidate.tag / "restored"
        base_restored = _find_restored_image(base_p, stem)
        cand_restored = _find_restored_image(cand_p, stem)
        if base_restored is None or cand_restored is None:
            continue
        save_compare_row(
            compare_dir / f"{stem}.png",
            panels=[input_rgb, load_rgb(base_restored), load_rgb(cand_restored)],
            labels=["输入", baseline.tag, candidate.tag],
            title=src.name,
        )

    combined = {
        baseline.tag: baseline_result.metrics,
        candidate.tag: candidate_result.metrics,
    }
    if "psnr" in baseline_result.metrics and "psnr" in candidate_result.metrics:
        combined["delta_psnr"] = (
            candidate_result.metrics["psnr"] - baseline_result.metrics["psnr"]
        )
    if "ssim" in baseline_result.metrics and "ssim" in candidate_result.metrics:
        combined["delta_ssim"] = (
            candidate_result.metrics["ssim"] - baseline_result.metrics["ssim"]
        )
    save_metrics_json(combined, out_dir / "compare_metrics.json")
    return combined


def compare_global_profiles(
    image_dir: Path,
    out_dir: Path,
    *,
    with_scratch: bool = False,
    hr: bool = False,
    gpu_id: str = "0",
    gt_dir: Path | None = None,
    max_images: int = 0,
) -> dict:
    """official vs custom 并排对比（custom：自训 Global + 自训划痕，缺失则回退 official）。"""
    out_dir = Path(out_dir).resolve()
    official = evaluate_global_restore(
        image_dir,
        out_dir,
        weight_profile="official",
        with_scratch=with_scratch,
        hr=hr,
        gpu_id=gpu_id,
        gt_dir=gt_dir,
        tag="official",
        max_images=max_images,
    )
    custom = evaluate_global_restore(
        image_dir,
        out_dir,
        weight_profile="custom",
        with_scratch=with_scratch,
        hr=hr,
        gpu_id=gpu_id,
        gt_dir=gt_dir,
        tag="custom",
        max_images=max_images,
    )

    compare_dir = ensure_dir(out_dir / "vs_official")
    images = list_images(Path(image_dir))
    if max_images > 0:
        images = images[:max_images]

    for src in images:
        stem = src.stem
        input_rgb = load_rgb(src)
        off_p = out_dir / "official" / "restored"
        cus_p = out_dir / "custom" / "restored"
        off_restored = _find_restored_image(off_p, stem)
        cus_restored = _find_restored_image(cus_p, stem)
        if off_restored is None or cus_restored is None:
            continue
        save_compare_row(
            compare_dir / f"{stem}.png",
            panels=[input_rgb, load_rgb(off_restored), load_rgb(cus_restored)],
            labels=["输入", "official", "custom"],
            title=src.name,
        )

    combined = {
        "official": official.metrics,
        "custom": custom.metrics,
    }
    if "psnr" in official.metrics and "psnr" in custom.metrics:
        combined["delta_psnr"] = custom.metrics["psnr"] - official.metrics["psnr"]
    if "ssim" in official.metrics and "ssim" in custom.metrics:
        combined["delta_ssim"] = custom.metrics["ssim"] - official.metrics["ssim"]
    save_metrics_json(combined, out_dir / "compare_metrics.json")
    get_settings.cache_clear()
    return combined


def _find_restored_image(restored_dir: Path, stem: str) -> Path | None:
    restored_dir = Path(restored_dir)
    if not restored_dir.is_dir():
        return None
    for ext in (".png", ".jpg", ".jpeg"):
        p = restored_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    matches = list(restored_dir.glob(f"{stem}*"))
    return matches[0] if matches else None
