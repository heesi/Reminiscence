# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Train scratch-detection UNet with online synthetic scratches."""

from __future__ import annotations

import model.train._omp_env  # noqa: F401  # before torch/numpy/cv2

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model.core.io import list_images
from model.train.eval.scratch_eval import evaluate_scratch_checkpoint
from model.train.eval.viz import plot_scalar_history, save_metrics_json
from model.train.scratch_detect.dataset import ScratchSynthDataset
from model.train.scratch_detect.model_factory import build_scratch_unet

_MODEL_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_IMAGES = _MODEL_ROOT / "datasets" / "scratch" / "clean"
_DEFAULT_OUT = _MODEL_ROOT / "checkpoints" / "custom" / "global" / "detection"


def _scale_batch(x: torch.Tensor, default_scale: int = 256) -> torch.Tensor:
    out = []
    for i in range(x.shape[0]):
        _, _, w, h = x[i : i + 1].shape
        if w < h:
            ow = default_scale
            oh = int(h / w * default_scale)
        else:
            oh = default_scale
            ow = int(w / h * default_scale)
        oh = int(round(oh / 16) * 16)
        ow = int(round(ow / 16) * 16)
        out.append(F.interpolate(x[i : i + 1], size=[oh, ow], mode="bilinear", align_corners=False))
    return torch.cat(out, dim=0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train scratch UNet with synthetic scratches")
    p.add_argument("--image_dir", type=str, default=str(_DEFAULT_IMAGES))
    p.add_argument("--checkpoints_dir", type=str, default=str(_DEFAULT_OUT))
    p.add_argument("--output_name", type=str, default="FT_Epoch_latest.pt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--crop_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--pos_weight", type=float, default=8.0)
    p.add_argument("--gpu_id", type=str, default="0")
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument(
        "--val_dir",
        type=str,
        default="",
        help="固定验证集目录；设置后按 --eval_every 跑 eval 并画曲线",
    )
    p.add_argument("--eval_every", type=int, default=5, help="每 N epoch 在 val_dir 上评估")
    p.add_argument(
        "--log_dir",
        type=str,
        default="",
        help="训练曲线与 eval 输出，默认 checkpoints_dir/train_logs",
    )
    return p.parse_args()


def save_checkpoint(model: torch.nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict()}, path)


def main() -> None:
    args = parse_args()
    device_id = int(args.gpu_id.split(",")[0].strip())
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")

    max_samples = args.max_samples if args.max_samples > 0 else None
    dataset = ScratchSynthDataset(
        Path(args.image_dir),
        crop_size=args.crop_size,
        max_samples=max_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_scratch_unet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    pos_w = torch.tensor([args.pos_weight], device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)

    out_dir = Path(args.checkpoints_dir).resolve()
    log_dir = Path(args.log_dir).resolve() if args.log_dir else out_dir / "train_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    val_dir = Path(args.val_dir).resolve() if args.val_dir else None
    val_images: list[Path] = []
    if val_dir:
        if not val_dir.is_dir():
            print(f"WARNING: --val_dir 不存在，跳过验证: {val_dir}")
            val_dir = None
        else:
            val_images = list_images(val_dir)
            if not val_images:
                print(
                    f"WARNING: --val_dir 下无图片，跳过验证 eval。"
                    f" 请往 {val_dir} 放入 jpg/png，或去掉 --val_dir。"
                )
                val_dir = None

    train_losses: list[float] = []
    val_ious: list[float] = []
    val_psnrs: list[float] = []
    val_ssims: list[float] = []
    val_epochs: list[int] = []

    print(f"device={device}, images={len(dataset)}, out={out_dir}, log={log_dir}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        t0 = time.time()

        for batch in loader:
            x = batch["input"].to(device)
            y = batch["mask"].to(device)
            x_scaled = _scale_batch(x)
            y_scaled = _scale_batch(y)
            optimizer.zero_grad()
            logits = model(x_scaled)
            if logits.shape[-2:] != y_scaled.shape[-2:]:
                logits = F.interpolate(logits, size=y_scaled.shape[-2:], mode="nearest")
            loss = criterion(logits, y_scaled)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg = epoch_loss / max(n_batches, 1)
        train_losses.append(avg)
        print(f"epoch {epoch}/{args.epochs}  loss={avg:.4f}  time={time.time() - t0:.1f}s")

        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_checkpoint(model, out_dir / f"epoch_{epoch}.pt")

        if val_dir and val_images and epoch % args.eval_every == 0:
            ckpt_tmp = log_dir / f"_eval_epoch_{epoch}.pt"
            save_checkpoint(model, ckpt_tmp)
            eval_out = log_dir / f"eval_epoch_{epoch:03d}"
            try:
                result = evaluate_scratch_checkpoint(
                    ckpt_tmp,
                    val_dir,
                    eval_out,
                    gpu_id=args.gpu_id,
                    tag="eval",
                )
                iou = result.metrics.get("iou", 0.0)
                psnr_v = result.metrics.get("psnr", 0.0)
                ssim_v = result.metrics.get("ssim", 0.0)
                val_ious.append(iou)
                val_psnrs.append(psnr_v)
                val_ssims.append(ssim_v)
                val_epochs.append(epoch)
                print(
                    f"  val IoU={iou:.4f}  PSNR={psnr_v:.2f}dB  SSIM={ssim_v:.4f}  -> {eval_out}"
                )
            except RuntimeError as err:
                print(f"  WARNING: 验证跳过: {err}")
            finally:
                ckpt_tmp.unlink(missing_ok=True)

    final_path = out_dir / args.output_name
    save_checkpoint(model, final_path)
    print(f"saved -> {final_path}")

    plot_scalar_history({"train_loss": train_losses}, log_dir / "training_curves.png", title="Train Loss")
    if val_ious:
        plot_scalar_history(
            {"val_iou": val_ious, "val_psnr": val_psnrs, "val_ssim": val_ssims},
            log_dir / "val_metrics_curve.png",
            title="Validation IoU / PSNR / SSIM",
            x_map={
                "val_iou": val_epochs,
                "val_psnr": val_epochs,
                "val_ssim": val_epochs,
            },
        )
    save_metrics_json(
        {
            "train_loss": train_losses,
            "val_iou": val_ious,
            "val_psnr": val_psnrs,
            "val_ssim": val_ssims,
            "val_epochs": val_epochs,
        },
        log_dir / "history.json",
    )
    print(f"训练曲线 -> {log_dir / 'training_curves.png'}")


if __name__ == "__main__":
    main()
