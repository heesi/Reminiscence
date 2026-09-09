"""Face enhancement inference options (replaces CLI argparse)."""

from __future__ import annotations

import sys
from argparse import Namespace

from model.core.settings import Settings
from model.stages.face_enhance.options.test_options import TestOptions


def build_face_test_options(
    settings: Settings,
    *,
    gpu_ids: str = "0",
    checkpoint_name: str = "Setting_9_epoch_100",
    load_size: int = 256,
    batch_size: int = 4,
    old_face_folder: str = "",
    results_dir: str = ".",
) -> Namespace:
    argv = [
        "test_face.py",
        "--gpu_ids",
        gpu_ids,
        "--name",
        checkpoint_name,
        "--load_size",
        str(load_size),
        "--batchSize",
        str(batch_size),
        "--label_nc",
        "18",
        "--no_instance",
        "--preprocess_mode",
        "resize",
        "--no_parsing_map",
        "--old_face_folder",
        old_face_folder,
        "--old_face_label_folder",
        ".",
        "--results_dir",
        results_dir,
        "--dataroot",
        ".",
    ]
    old_argv = sys.argv
    sys.argv = argv
    try:
        opt = TestOptions().parse(save=False)
    finally:
        sys.argv = old_argv
    opt.checkpoints_dir = str(settings.face_checkpoints_dir())
    return opt
