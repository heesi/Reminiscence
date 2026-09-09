"""干净图目录 + 在线合成划痕。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

from model.core.io import list_images
from model.train.scratch_detect.synthesize import synthesize_scratches


class ScratchSynthDataset(Dataset):
    def __init__(
        self,
        image_dir: Path,
        crop_size: int = 256,
        min_image_size: int = 256,
        max_samples: int | None = None,
    ) -> None:
        self.image_dir = Path(image_dir).resolve()
        self.crop_size = crop_size
        self.min_image_size = min_image_size
        paths = list_images(self.image_dir)
        self.paths = paths[:max_samples] if max_samples else paths
        if not self.paths:
            raise RuntimeError(f"未在 {self.image_dir} 找到图片")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        path = self.paths[index % len(self.paths)]
        rgb = Image.open(path).convert("RGB")
        w, h = rgb.size
        if min(w, h) < self.min_image_size:
            scale = self.min_image_size / min(w, h)
            rgb = rgb.resize((int(w * scale), int(h * scale)), Image.BICUBIC)

        w, h = rgb.size
        cs = self.crop_size
        if w > cs and h > cs:
            x0 = np.random.randint(0, w - cs)
            y0 = np.random.randint(0, h - cs)
            rgb = rgb.crop((x0, y0, x0 + cs, y0 + cs))
        else:
            rgb = rgb.resize((cs, cs), Image.BICUBIC)

        gray = np.array(rgb.convert("L"), dtype=np.uint8)
        scratched, mask = synthesize_scratches(gray)

        scratched_t = T.ToTensor()(Image.fromarray(scratched))
        scratched_t = T.Normalize([0.5], [0.5])(scratched_t)
        mask_t = torch.from_numpy(mask).unsqueeze(0).float()

        return {"input": scratched_t, "mask": mask_t}
