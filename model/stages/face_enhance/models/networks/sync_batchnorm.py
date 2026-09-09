"""缺失 sync_batchnorm 时的推理回退实现。"""

import torch.nn as nn

SynchronizedBatchNorm2d = nn.BatchNorm2d
