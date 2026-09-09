#!/usr/bin/env python3
"""Global 全图修复离线评估 — 产出对比图 + PSNR/SSIM（有 GT 时）。

  python model/scripts/eval_global_restore.py \\
    --image_dir model/datasets/eval/global/input \\
    --out_dir model/checkpoints/eval/global \\
    --with_scratch \\
    --compare_official
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.train.eval.global_eval import compare_global_profiles, evaluate_global_restore  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="评估 Global 全图修复")
    p.add_argument(
        "--image_dir",
        type=str,
        default=str(ROOT / "model" / "datasets" / "eval" / "global" / "input"),
    )
    p.add_argument(
        "--gt_dir",
        type=str,
        default="",
        help="可选干净参考图目录（同名 stem），用于 PSNR/SSIM",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default=str(ROOT / "model" / "checkpoints" / "eval" / "global"),
    )
    p.add_argument("--weight_profile", choices=("official", "custom"), default="official")
    p.add_argument("--with_scratch", action="store_true")
    p.add_argument("--hr", action="store_true")
    p.add_argument("--gpu_id", type=str, default="0")
    p.add_argument("--max_images", type=int, default=0)
    p.add_argument(
        "--compare_official",
        action="store_true",
        help="official vs custom 并排对比（custom 仅替换划痕 UNet）",
    )
    args = p.parse_args()

    image_dir = Path(args.image_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    gt_dir = Path(args.gt_dir).resolve() if args.gt_dir else None

    if args.compare_official:
        result = compare_global_profiles(
            image_dir,
            out_dir,
            with_scratch=args.with_scratch,
            hr=args.hr,
            gpu_id=args.gpu_id,
            gt_dir=gt_dir,
            max_images=args.max_images,
        )
        print("official:", result.get("official", {}))
        print("custom:  ", result.get("custom", {}))
        if "delta_psnr" in result:
            print(f"delta PSNR={result['delta_psnr']:+.2f}dB  SSIM={result.get('delta_ssim', 0):+.4f}")
    else:
        result = evaluate_global_restore(
            image_dir,
            out_dir,
            weight_profile=args.weight_profile,
            with_scratch=args.with_scratch,
            hr=args.hr,
            gpu_id=args.gpu_id,
            gt_dir=gt_dir,
            max_images=args.max_images,
        )
        m = result.metrics
        if "psnr" in m:
            print(f"PSNR={m['psnr']:.2f}dB  SSIM={m['ssim']:.4f}")
        print("metrics:", m)

    print(f"输出目录: {out_dir}")


if __name__ == "__main__":
    main()
