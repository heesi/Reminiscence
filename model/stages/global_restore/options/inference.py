"""Global restoration inference options (replaces CLI argparse)."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import torch

from model.core.settings import Settings
from model.stages.global_restore.options.test_options import TestOptions


def _apply_parameter_set(opt: Namespace) -> None:
    opt.serial_batches = True
    opt.no_flip = True
    opt.label_nc = 0
    opt.n_downsample_global = 3
    opt.mc = 64
    opt.k_size = 4
    opt.start_r = 1
    opt.mapping_n_block = 6
    opt.map_mc = 512
    opt.no_instance = True

    if getattr(opt, "Quality_restore", False):
        opt.name = "mapping_quality"
        opt.load_pretrainA = str(Path(opt.checkpoints_dir) / "VAE_A_quality")
        opt.load_pretrainB = str(Path(opt.checkpoints_dir) / "VAE_B_quality")
    if getattr(opt, "Scratch_and_Quality_restore", False):
        opt.NL_res = True
        opt.use_SN = True
        opt.correlation_renormalize = True
        opt.NL_use_mask = True
        opt.NL_fusion_method = "combine"
        opt.non_local = "Setting_42"
        opt.name = "mapping_scratch"
        opt.load_pretrainA = str(Path(opt.checkpoints_dir) / "VAE_A_quality")
        opt.load_pretrainB = str(Path(opt.checkpoints_dir) / "VAE_B_scratch")
        if getattr(opt, "HR", False):
            opt.mapping_exp = 1
            opt.inference_optimize = True
            opt.mask_dilation = 3
            opt.name = "mapping_Patch_Attention"


def _finalize_gpu_ids(opt: Namespace) -> None:
    str_ids = str(opt.gpu_ids).split(",")
    opt.gpu_ids = []
    for str_id in str_ids:
        int_id = int(str_id)
        if int_id >= 0:
            opt.gpu_ids.append(int_id)
    if len(opt.gpu_ids) > 0 and torch.cuda.is_available():
        torch.cuda.set_device(opt.gpu_ids[0])


def build_test_options(
    settings: Settings,
    *,
    quality_restore: bool = False,
    scratch_restore: bool = False,
    hr: bool = False,
    gpu_ids: str = "0",
    test_input: str = "",
    test_mask: str = "",
    outputs_dir: str = "",
    test_mode: str = "Full",
    checkpoints_dir: str | None = None,
) -> Namespace:
    parser = TestOptions()
    parser.initialize()
    argv = [
        "--gpu_ids",
        gpu_ids,
        "--test_input",
        test_input,
        "--outputs_dir",
        outputs_dir,
        "--test_mode",
        test_mode,
    ]
    if quality_restore:
        argv.append("--Quality_restore")
    if scratch_restore:
        argv.extend(["--Scratch_and_Quality_restore", "--test_mask", test_mask])
    if hr:
        argv.append("--HR")

    opt = parser.parser.parse_args(argv)
    opt.isTrain = False
    if checkpoints_dir:
        opt.checkpoints_dir = str(Path(checkpoints_dir).resolve())
    else:
        opt.checkpoints_dir = str(settings.resolve_checkpoint("global/restoration"))
    _finalize_gpu_ids(opt)
    _apply_parameter_set(opt)
    return opt
