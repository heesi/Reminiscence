"""人脸增强推理（由 Face_Enhancement/test_face.py 迁移）。

按 checkpoint_name + gpu 缓存 Pix2PixModel；输出文件名与 crop 保持一致。
"""

from __future__ import annotations

from pathlib import Path

import torch
import torchvision.utils as vutils

from model.core.io import ensure_dir, list_images
from model.core.settings import Settings, get_settings
from model.stages.face_enhance.data import create_dataloader
from model.stages.face_enhance.models.pix2pix_model import Pix2PixModel
from model.stages.face_enhance.options import build_face_test_options


def _get_or_create_model(settings: Settings, opt) -> Pix2PixModel:
    # 与 global_restore 相同思路：同配置下复用已 load 的权重
    if not hasattr(run_face_enhance, "_model_cache"):
        run_face_enhance._model_cache = {}
    key = (opt.name, tuple(opt.gpu_ids))
    if key not in run_face_enhance._model_cache:
        model = Pix2PixModel(opt)
        model.eval()
        run_face_enhance._model_cache[key] = model
    return run_face_enhance._model_cache[key]


def run_face_enhance(
    face_folder: Path,
    output_dir: Path,
    gpu_ids: str,
    checkpoint_name: str,
    load_size: int,
    batch_size: int,
    settings: Settings | None = None,
) -> Path:
    settings = settings or get_settings()
    output_dir = ensure_dir(output_dir)
    each_img = ensure_dir(output_dir / "each_img")

    if not list_images(face_folder):
        return each_img

    opt = build_face_test_options(
        settings,
        gpu_ids=gpu_ids,
        checkpoint_name=checkpoint_name,
        load_size=load_size,
        batch_size=batch_size,
        old_face_folder=str(face_folder.resolve()),
        results_dir=str(output_dir),
    )
    model = _get_or_create_model(settings, opt)
    dataloader = create_dataloader(opt)

    with torch.no_grad():
        for i, data_i in enumerate(dataloader):
            if i * opt.batchSize >= opt.how_many:
                break
            generated = model(data_i, mode="inference")
            for b in range(generated.shape[0]):
                img_name = Path(data_i["path"][b]).name
                vutils.save_image((generated[b] + 1) / 2, each_img / img_name)

    return each_img
