#!/usr/bin/env python3
"""端到端 restore 标杆评估：原图 | official 全流程 | custom 全流程。

  python model/scripts/eval_restore_benchmark.py \\
    --image_dir model/datasets/eval/benchmark \\
    --out_dir model/checkpoints/eval/benchmark \\
    --with_scratch
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.train.eval.restore_benchmark import run_restore_benchmark  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="端到端 restore 标杆对比")
    p.add_argument(
        "--image_dir",
        type=str,
        default=str(ROOT / "model" / "datasets" / "eval" / "benchmark"),
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default=str(ROOT / "model" / "checkpoints" / "eval" / "benchmark"),
    )
    p.add_argument("--with_scratch", action="store_true", default=True)
    p.add_argument("--no_scratch", action="store_true")
    p.add_argument("--hr", action="store_true")
    p.add_argument("--gpu_id", type=str, default="0")
    p.add_argument("--max_images", type=int, default=0)
    p.add_argument(
        "--gt_dir",
        type=str,
        default="",
        help="干净参考图目录（同名 stem），用于 PSNR/SSIM",
    )
    args = p.parse_args()

    with_scratch = args.with_scratch and not args.no_scratch
    gt_dir = Path(args.gt_dir).resolve() if args.gt_dir else None
    summary = run_restore_benchmark(
        Path(args.image_dir).resolve(),
        Path(args.out_dir).resolve(),
        with_scratch=with_scratch,
        hr=args.hr,
        gpu_id=args.gpu_id,
        gt_dir=gt_dir,
        max_images=args.max_images,
    )
    if summary.get("custom_psnr") is not None:
        print(
            f"custom  PSNR={summary['custom_psnr']:.2f}dB SSIM={summary['custom_ssim']:.4f}"
        )
        print(
            f"official PSNR={summary['official_psnr']:.2f}dB SSIM={summary['official_ssim']:.4f}"
        )
        print(f"delta   PSNR={summary.get('delta_psnr', 0):+.2f}dB SSIM={summary.get('delta_ssim', 0):+.4f}")
    print("summary:", summary)
    print(f"输出: {args.out_dir}/compare/*.png")


if __name__ == "__main__":
    main()
