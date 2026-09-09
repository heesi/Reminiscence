# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import os

import torch.utils.data as data
from PIL import Image

from model.train.global_train.data.image_list import IMG_EXTENSIONS, make_dataset

# Re-export for callers that import from image_folder
__all__ = ["IMG_EXTENSIONS", "make_dataset", "default_loader", "ImageFolder"]


def default_loader(path):
    return Image.open(path).convert("RGB")


class ImageFolder(data.Dataset):

    def __init__(self, root, transform=None, return_paths=False, loader=default_loader):
        imgs = make_dataset(root)
        if len(imgs) == 0:
            raise RuntimeError(
                "Found 0 images in: "
                + root
                + "\nSupported image extensions are: "
                + ",".join(IMG_EXTENSIONS)
            )

        self.root = root
        self.imgs = imgs
        self.transform = transform
        self.return_paths = return_paths
        self.loader = loader

    def __getitem__(self, index):
        path = self.imgs[index]
        img = self.loader(path)
        if self.transform is not None:
            img = self.transform(img)
        if self.return_paths:
            return img, path
        return img

    def __len__(self):
        return len(self.imgs)
