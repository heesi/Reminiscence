"""全图修复推理（由 Global/test.py 迁移）。

quality 分支：直接读原图，VAE + mapping_quality。
scratch 分支：用 stage0 的 mask 挖洞后再修复；hr=True 时换 Patch Attention 权重。
"""

from __future__ import annotations

import gc
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.utils as vutils
from PIL import Image

from model.core.exceptions import StageError
from model.core.io import ensure_dir, list_images
from model.core.logging import get_logger
from model.core.settings import Settings, get_settings
from model.stages.global_restore.models.mapping_model import Pix2PixHDModel_Mapping
from model.stages.global_restore.options import build_test_options

logger = get_logger(__name__)

# NL+Res 注意力显存 ≈ (H/4·W/4)²；8GB 卡安全边长约 640，OOM 时继续降级
_SCRATCH_FALLBACK_SIDES = (640, 512, 384)


def _data_transforms(img: Image.Image, method=Image.BILINEAR, scale=False) -> Image.Image:
    ow, oh = img.size
    pw, ph = ow, oh
    if scale:
        if ow < oh:
            ow = 256
            oh = ph / pw * 256
        else:
            oh = 256
            ow = pw / ph * 256
    h = int(round(oh / 4) * 4)
    w = int(round(ow / 4) * 4)
    if (h == ph) and (w == pw):
        return img
    return img.resize((w, h), method)


def _fit_max_side(img: Image.Image, max_side: int, *, method=Image.BILINEAR) -> Image.Image:
    """等比缩小到最长边不超过 max_side，并对齐到 4 的倍数。"""
    if max_side <= 0:
        return img
    ow, oh = img.size
    if max(ow, oh) <= max_side:
        return img
    if ow >= oh:
        nw = max_side
        nh = int(round(oh * max_side / ow))
    else:
        nh = max_side
        nw = int(round(ow * max_side / oh))
    nw = max(4, int(round(nw / 4) * 4))
    nh = max(4, int(round(nh / 4) * 4))
    return img.resize((nw, nh), method)


def _scratch_side_candidates(primary: int) -> tuple[int, ...]:
    sides: list[int] = []
    for side in (primary, *_SCRATCH_FALLBACK_SIDES):
        if side > 0 and side not in sides:
            sides.append(side)
    return tuple(sides)


def _irregular_hole_synthesize(img: Image.Image, mask: Image.Image) -> Image.Image:
    img_np = np.array(img).astype("uint8")
    mask_np = np.array(mask).astype("uint8") / 255
    img_new = img_np * (1 - mask_np) + mask_np * 255
    return Image.fromarray(img_new.astype("uint8")).convert("RGB")


def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    arr = ((tensor.detach().cpu().float() + 1.0) / 2.0).clamp(0, 1)
    arr = (arr.squeeze(0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def _release_cuda_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _prepare_scratch_batch(
    pil_input: Image.Image,
    mask: Image.Image,
    *,
    max_side: int,
    mask_dilation: int,
    img_transform,
    mask_transform,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
    original_size = pil_input.size
    working = pil_input
    working_mask = mask
    if max_side > 0 and max(original_size) > max_side:
        working = _fit_max_side(pil_input, max_side)
        working_mask = _fit_max_side(mask, max_side, method=Image.NEAREST)
    if mask_dilation != 0:
        kernel = np.ones((3, 3), np.uint8)
        mask_arr = cv2.dilate(np.array(working_mask), kernel, iterations=mask_dilation)
        working_mask = Image.fromarray(mask_arr.astype("uint8"))
    hole = _irregular_hole_synthesize(working, working_mask)
    mask_t = mask_transform(working_mask)[:1, :, :].unsqueeze(0)
    tensor_input = img_transform(hole).unsqueeze(0)
    return tensor_input, mask_t, original_size


def _is_cuda_oom(exc: BaseException) -> bool:
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _run_inference(model: Pix2PixHDModel_Mapping, tensor_input: torch.Tensor, mask_t: torch.Tensor):
    _release_cuda_memory()
    with torch.no_grad():
        return model.inference(tensor_input, mask_t)


def _get_or_create_model(settings: Settings, opt) -> Pix2PixHDModel_Mapping:
    if not hasattr(run_quality_restore, "_model_cache"):
        run_quality_restore._model_cache = {}
    key = (opt.checkpoints_dir, opt.name, opt.gpu_ids[0] if opt.gpu_ids else -1)
    if key not in run_quality_restore._model_cache:
        model = Pix2PixHDModel_Mapping()
        model.initialize(opt)
        model.eval()
        run_quality_restore._model_cache[key] = model
    return run_quality_restore._model_cache[key]


def _infer_scratch_with_retry(
    model: Pix2PixHDModel_Mapping,
    *,
    input_name: str,
    pil_input: Image.Image,
    mask: Image.Image,
    max_side: int,
    mask_dilation: int,
    img_transform,
    mask_transform,
) -> tuple[torch.Tensor, tuple[int, int]]:
    last_error: Exception | None = None
    for side in _scratch_side_candidates(max_side):
        tensor_input, mask_t, original_size = _prepare_scratch_batch(
            pil_input,
            mask,
            max_side=side,
            mask_dilation=mask_dilation,
            img_transform=img_transform,
            mask_transform=mask_transform,
        )
        if side != max_side or max(pil_input.size) > side:
            logger.info(
                "scratch_restore infer job_input=%s working=%sx%s max_side=%d",
                input_name,
                tensor_input.shape[3],
                tensor_input.shape[2],
                side,
            )
        try:
            generated = _run_inference(model, tensor_input, mask_t)
            return generated, original_size
        except Exception as ex:
            if not _is_cuda_oom(ex):
                raise
            last_error = ex
            logger.warning(
                "scratch_restore OOM job_input=%s max_side=%d: %s",
                input_name,
                side,
                ex,
            )
            _release_cuda_memory()

    raise StageError(
        "global_restore",
        f"{input_name}: CUDA OOM（已尝试 max_side={_scratch_side_candidates(max_side)}）。"
        f"请缩小图片、降低 GLOBAL_RESTORE_MAX_SIDE，或关闭划痕修复。最后错误: {last_error}",
    )


def _run_restore(
    settings: Settings,
    *,
    quality_restore: bool,
    scratch_restore: bool,
    hr: bool,
    test_input: Path,
    test_mask: Path | None,
    outputs_dir: Path,
    gpu_ids: str,
    global_restoration_dir: Path | None = None,
) -> Path:
    outputs_dir = ensure_dir(outputs_dir)
    restored_dir = ensure_dir(outputs_dir / "restored_image")
    ensure_dir(outputs_dir / "input_image")
    ensure_dir(outputs_dir / "origin")

    if scratch_restore:
        _release_cuda_memory()

    opt = build_test_options(
        settings,
        quality_restore=quality_restore,
        scratch_restore=scratch_restore,
        hr=hr,
        gpu_ids=gpu_ids,
        test_input=str(test_input),
        test_mask=str(test_mask or ""),
        outputs_dir=str(outputs_dir),
        test_mode="Full",
        checkpoints_dir=str(global_restoration_dir) if global_restoration_dir else None,
    )
    model = _get_or_create_model(settings, opt)

    input_root = Path(test_input).resolve()
    images = list_images(input_root)
    if not images and input_root.is_file():
        images = [input_root]
    if not images:
        raise StageError("global_restore", "未找到输入图片")

    img_transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )
    mask_transform = transforms.ToTensor()

    mask_loader: list[Path] = []
    if scratch_restore and test_mask:
        mask_loader = list_images(Path(test_mask))

    saved_count = 0
    max_side = settings.global_restore_max_side if scratch_restore and not hr else 0

    for i, input_path in enumerate(images):
        input_name = input_path.name
        pil_input = Image.open(input_path).convert("RGB")

        if opt.NL_use_mask and mask_loader:
            mask_path = mask_loader[i]
            mask = Image.open(mask_path).convert("RGB")
            generated, original_size = _infer_scratch_with_retry(
                model,
                input_name=input_name,
                pil_input=pil_input,
                mask=mask,
                max_side=max_side,
                mask_dilation=opt.mask_dilation,
                img_transform=img_transform,
                mask_transform=mask_transform,
            )
            tensor_input = None
        else:
            if opt.test_mode == "Scale":
                pil_input = _data_transforms(pil_input, scale=True)
            elif opt.test_mode == "Full":
                pil_input = _data_transforms(pil_input, scale=False)
            original_size = pil_input.size
            tensor_input = img_transform(pil_input).unsqueeze(0)
            mask_t = torch.zeros_like(tensor_input)
            try:
                generated = _run_inference(model, tensor_input, mask_t)
            except Exception as ex:
                raise StageError("global_restore", f"{input_name}: {ex}") from ex

        if input_name.endswith(".jpg"):
            input_name = input_name[:-4] + ".png"

        if tensor_input is not None:
            vutils.save_image(
                (tensor_input + 1.0) / 2.0,
                outputs_dir / "input_image" / input_name,
                nrow=1,
                padding=0,
                normalize=True,
            )

        restored_pil = _tensor_to_pil(generated)
        if restored_pil.size != original_size:
            restored_pil = restored_pil.resize(original_size, Image.BILINEAR)
        restored_pil.save(restored_dir / input_name)

        origin_full = Image.open(input_path).convert("RGB")
        origin_full.save(outputs_dir / "origin" / input_name)
        saved_count += 1
        _release_cuda_memory()

    if saved_count == 0:
        raise StageError("global_restore", "未生成任何修复结果")

    return restored_dir


def run_quality_restore(
    test_input: Path,
    outputs_dir: Path,
    gpu_ids: str,
    settings: Settings | None = None,
    test_mode: str = "Full",
    global_restoration_dir: Path | None = None,
) -> Path:
    settings = settings or get_settings()
    return _run_restore(
        settings,
        quality_restore=True,
        scratch_restore=False,
        hr=False,
        test_input=test_input,
        test_mask=None,
        outputs_dir=outputs_dir,
        gpu_ids=gpu_ids,
        global_restoration_dir=global_restoration_dir,
    )


def run_scratch_restore(
    test_input: Path,
    test_mask: Path,
    outputs_dir: Path,
    gpu_ids: str,
    hr: bool = False,
    settings: Settings | None = None,
    global_restoration_dir: Path | None = None,
) -> Path:
    settings = settings or get_settings()
    return _run_restore(
        settings,
        quality_restore=False,
        scratch_restore=True,
        hr=hr,
        test_input=test_input,
        test_mask=test_mask,
        outputs_dir=outputs_dir,
        gpu_ids=gpu_ids,
        global_restoration_dir=global_restoration_dir,
    )
