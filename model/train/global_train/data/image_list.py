# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Image path listing without PyTorch (used by create_bigfile)."""

from __future__ import annotations

import os

IMG_EXTENSIONS = (
    ".jpg",
    ".JPG",
    ".jpeg",
    ".JPEG",
    ".png",
    ".PNG",
    ".ppm",
    ".PPM",
    ".bmp",
    ".BMP",
    ".tiff",
)


def is_image_file(filename: str) -> bool:
    return any(filename.endswith(ext) for ext in IMG_EXTENSIONS)


def make_dataset(directory: str) -> list[str]:
    images: list[str] = []
    assert os.path.isdir(directory), "%s is not a valid directory" % directory

    for root, _, fnames in sorted(os.walk(directory)):
        for fname in fnames:
            if is_image_file(fname):
                images.append(os.path.join(root, fname))

    return images
