#!/usr/bin/env python3
"""划痕检测 UNet 离线评估 — 产出 metrics.json + 对比拼图。

在 reminiscence/ 根目录执行：
  python model/scripts/eval_scratch_detect.py \\
    --checkpoint model/checkpoints/custom/global/detection/FT_Epoch_latest.pt \\
    --image_dir model/datasets/eval/scratch/images \\
    --out_dir model/checkpoints/custom/global/detection/eval
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import model.train._omp_env  # noqa: F401, E402

import argparse

from model.train.eval.scratch_eval import (  # noqa: E402
    compare_scratch_checkpoints,
    default_official_scratch_ckpt,
    evaluate_scratch_checkpoint,
)


def main() -> None:
    p = argparse.ArgumentParser(description="评估划痕检测 UNet")
    p.add_argument("--checkpoint", type=str, required=True, help="待评估 .pt 权重")
    p.add_argument(
        "--image_dir",
        type=str,
        default=str(ROOT / "model" / "datasets" / "eval" / "scratch" / "images"),
        help="验证图片目录",
    )
    p.add_argument(
        "--mask_dir",
        type=str,
        default="",
        help="可选 GT mask 目录（与图片同名 stem）",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="",
        help="输出目录，默认 checkpoint 同目录下的 eval/",
    )
    p.add_argument("--gpu_id", type=str, default="0")
    p.add_argument("--threshold", type=float, default=0.4)
    p.add_argument(
        "--no_synth_gt",
        action="store_true",
        help="禁用在线合成 GT（需提供 --mask_dir）",
    )
    p.add_argument("--crop_size", type=int, default=256)
    p.add_argument("--max_images", type=int, default=0)
    p.add_argument(
        "--compare_official",
        action="store_true",
        help="同时评估 official 权重并生成 vs_official/ 并排对比",
    )
    p.add_argument(
        "--official_checkpoint",
        type=str,
        default="",
        help="官方权重路径，默认 checkpoints/official/.../FT_Epoch_latest.pt",
    )
    args = p.parse_args()

    ckpt = Path(args.checkpoint).resolve()
    image_dir = Path(args.image_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else ckpt.parent / "eval"
    mask_dir = Path(args.mask_dir).resolve() if args.mask_dir else None
    use_synth = not args.no_synth_gt

    kwargs = dict(
        mask_dir=mask_dir,
        gpu_id=args.gpu_id,
        threshold=args.threshold,
        use_synth_gt=use_synth,
        crop_size=args.crop_size,
        max_images=args.max_images,
    )

    if args.compare_official:
        official = (
            Path(args.official_checkpoint).resolve()
            if args.official_checkpoint
            else default_official_scratch_ckpt()
        )
        result = compare_scratch_checkpoints(ckpt, official, image_dir, out_dir, **kwargs)
        print(f"custom  IoU={result['custom'].get('iou', 0):.4f}  PSNR={result['custom'].get('psnr', 0):.2f}dB  SSIM={result['custom'].get('ssim', 0):.4f}")
        print(f"official IoU={result['official'].get('iou', 0):.4f}  PSNR={result['official'].get('psnr', 0):.2f}dB  SSIM={result['official'].get('ssim', 0):.4f}")
        print(f"delta   IoU={result.get('delta_iou', 0):+.4f}  PSNR={result.get('delta_psnr', 0):+.2f}dB  SSIM={result.get('delta_ssim', 0):+.4f}")
    else:
        result = evaluate_scratch_checkpoint(ckpt, image_dir, out_dir, tag="eval", **kwargs)
        m = result.metrics
        print(
            f"IoU={m.get('iou', 0):.4f}  F1={m.get('f1', 0):.4f}  "
            f"PSNR={m.get('psnr', 0):.2f}dB  SSIM={m.get('ssim', 0):.4f}"
        )

    print(f"输出目录: {out_dir}")
    print("  metrics.json / *.png 对比图")


if __name__ == "__main__":
    main()
