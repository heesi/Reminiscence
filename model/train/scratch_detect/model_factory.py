"""与推理 runner 一致的 UNet 构造。"""

from __future__ import annotations

from model.stages.scratch_detect.models import networks


def build_scratch_unet() -> networks.UNet:
    return networks.UNet(
        in_channels=1,
        out_channels=1,
        depth=4,
        conv_num=2,
        wf=6,
        padding=True,
        batch_norm=True,
        up_mode="upsample",
        with_tanh=False,
        sync_bn=True,
        antialiasing=True,
    )
