#!/usr/bin/env python
"""Pack photos into Global training .bigfile (wrapper; safe entry from repo root).

Usage (in reminiscence/):
  python model/scripts/pack_global_bigfile.py --image_dir model/datasets/global/VOC
  python model/scripts/pack_global_bigfile.py --indir model/datasets/global --folders VOC
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.train.global_train.data.create_bigfile import main  # noqa: E402

if __name__ == "__main__":
    main()
