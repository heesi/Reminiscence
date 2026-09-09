#!/usr/bin/env python3
"""自训权重离线评估 — 显式传路径，不修改环境变量，不影响推理服务。

在 reminiscence/ 根目录执行：

  # 自训 Global vs 官方 Global（quality 模式，无划痕）
  python model/scripts/eval_self_trained.py --what global --compare_official

  # 自训 Global + 自训划痕 UNet vs 官方（scratch 全流程）
  python model/scripts/eval_self_trained.py --what global --with_scratch --compare_official

  # 仅划痕 UNet 对比（与 eval_scratch_detect.py 等价，但默认路径已填好）
  python model/scripts/eval_self_trained.py --what scratch --compare_official

  # Global + 划痕 一起对比
  python model/scripts/eval_self_trained.py --what all --compare_official
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import model.train._omp_env  # noqa: F401, E402

from model.train.eval.global_eval import (  # noqa: E402
    GlobalCheckpointConfig,
    compare_global_checkpoints,
    default_official_global_restoration_dir,
    default_official_scratch_checkpoint,
    default_self_trained_global_restoration_dir,
    default_self_trained_scratch_checkpoint,
    evaluate_global_with_checkpoints,
)
from model.train.eval.scratch_eval import (  # noqa: E402
    compare_scratch_checkpoints,
    evaluate_scratch_checkpoint,
)


def _resolve(path_str: str, default: Path) -> Path:
    return Path(path_str).resolve() if path_str else default.resolve()


def _run_global(args: argparse.Namespace) -> None:
    image_dir = Path(args.image_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    gt_dir = Path(args.gt_dir).resolve() if args.gt_dir else None

    official_global = _resolve(args.official_global_dir, default_official_global_restoration_dir())
    self_global = _resolve(args.self_global_dir, default_self_trained_global_restoration_dir())
    official_scratch = _resolve(args.official_scratch_checkpoint, default_official_scratch_checkpoint())
    self_scratch = _resolve(args.self_scratch_checkpoint, default_self_trained_scratch_checkpoint())

    if args.compare_official:
        baseline = GlobalCheckpointConfig(
            global_restoration_dir=official_global,
            scratch_checkpoint=official_scratch if args.with_scratch else None,
            tag="official",
        )
        candidate = GlobalCheckpointConfig(
            global_restoration_dir=self_global,
            scratch_checkpoint=self_scratch if args.with_scratch else None,
            tag="self_trained",
        )
        result = compare_global_checkpoints(
            image_dir,
            out_dir / "global",
            baseline,
            candidate,
            with_scratch=args.with_scratch,
            hr=args.hr,
            gpu_id=args.gpu_id,
            gt_dir=gt_dir,
            max_images=args.max_images,
        )
        print("official:    ", result.get("official", {}))
        print("self_trained:", result.get("self_trained", {}))
        if "delta_psnr" in result:
            print(
                f"delta PSNR={result['delta_psnr']:+.2f}dB  "
                f"SSIM={result.get('delta_ssim', 0):+.4f}"
            )
        print(f"输出: {out_dir / 'global'}/vs_baseline/*.png")
    else:
        config = GlobalCheckpointConfig(
            global_restoration_dir=self_global,
            scratch_checkpoint=self_scratch if args.with_scratch else None,
            tag="self_trained",
        )
        result = evaluate_global_with_checkpoints(
            image_dir,
            out_dir / "global",
            config,
            with_scratch=args.with_scratch,
            hr=args.hr,
            gpu_id=args.gpu_id,
            gt_dir=gt_dir,
            max_images=args.max_images,
        )
        print("self_trained:", result.metrics)
        print(f"输出: {result.out_dir}/samples/*.png")


def _run_scratch(args: argparse.Namespace) -> None:
    image_dir = Path(args.scratch_image_dir).resolve()
    out_dir = (Path(args.out_dir).resolve() / "scratch")
    self_scratch = _resolve(args.self_scratch_checkpoint, default_self_trained_scratch_checkpoint())
    official_scratch = _resolve(args.official_scratch_checkpoint, default_official_scratch_checkpoint())

    kwargs = dict(
        gpu_id=args.gpu_id,
        threshold=args.threshold,
        crop_size=args.crop_size,
        max_images=args.max_images,
    )

    if args.compare_official:
        result = compare_scratch_checkpoints(
            self_scratch, official_scratch, image_dir, out_dir, **kwargs
        )
        print(f"self_trained IoU={result['custom'].get('iou', 0):.4f}  "
              f"PSNR={result['custom'].get('psnr', 0):.2f}dB")
        print(f"official     IoU={result['official'].get('iou', 0):.4f}  "
              f"PSNR={result['official'].get('psnr', 0):.2f}dB")
        print(f"delta        IoU={result.get('delta_iou', 0):+.4f}  "
              f"PSNR={result.get('delta_psnr', 0):+.2f}dB")
    else:
        result = evaluate_scratch_checkpoint(
            self_scratch, image_dir, out_dir, tag="self_trained", **kwargs
        )
        m = result.metrics
        print(f"IoU={m.get('iou', 0):.4f}  PSNR={m.get('psnr', 0):.2f}dB  SSIM={m.get('ssim', 0):.4f}")

    print(f"输出: {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="自训权重评估（显式路径，不改环境变量）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--what",
        choices=("global", "scratch", "all"),
        default="all",
        help="评估范围：global / scratch / all（默认 all）",
    )
    p.add_argument(
        "--compare_official",
        action="store_true",
        help="与官方权重并排对比",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default=str(ROOT / "model" / "checkpoints" / "eval" / "self_trained"),
        help="输出根目录",
    )
    p.add_argument("--gpu_id", type=str, default="0")
    p.add_argument("--max_images", type=int, default=0, help="0=全部")

    # Global
    p.add_argument(
        "--image_dir",
        type=str,
        default=str(ROOT / "model" / "datasets" / "eval" / "global" / "input"),
        help="Global 验证图目录",
    )
    p.add_argument("--gt_dir", type=str, default="", help="干净参考图（算 PSNR/SSIM）")
    p.add_argument("--with_scratch", action="store_true", help="Global 走划痕修复分支")
    p.add_argument("--hr", action="store_true")
    p.add_argument(
        "--self_global_dir",
        type=str,
        default="",
        help="自训 Global 权重目录（含 VAE_A_quality 等子目录）",
    )
    p.add_argument("--official_global_dir", type=str, default="")
    p.add_argument("--self_scratch_checkpoint", type=str, default="")
    p.add_argument("--official_scratch_checkpoint", type=str, default="")

    # Scratch
    p.add_argument(
        "--scratch_image_dir",
        type=str,
        default=str(ROOT / "model" / "datasets" / "eval" / "scratch" / "images"),
    )
    p.add_argument("--threshold", type=float, default=0.4)
    p.add_argument("--crop_size", type=int, default=256)

    args = p.parse_args()

    if args.what in ("global", "all"):
        _run_global(args)
    if args.what in ("scratch", "all"):
        _run_scratch(args)


if __name__ == "__main__":
    main()
