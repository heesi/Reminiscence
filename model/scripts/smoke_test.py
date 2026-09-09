"""环境配置完成后的快速自检。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import model.core._omp_env  # noqa: F401, E402

from model.core.settings import get_settings  # noqa: E402


def main() -> None:
    settings = get_settings()
    print(f"weight_profile:          {settings.weight_profile}")
    print(f"official_checkpoint_root: {settings.official_checkpoint_root}")
    print(f"custom_checkpoint_root:   {settings.custom_checkpoint_root}")
    print(f"scratch_detection_source: {settings.scratch_detection_source()}")
    print(f"global_restoration_source: {settings.global_restoration_source()}")
    print(f"dlib_predictor:           {settings.dlib_predictor_path}")
    print(f"default_gpu:              {settings.default_gpu}")

    missing = settings.missing_checkpoints()
    dlib_ok = settings.dlib_predictor_path.is_file()
    dlib_size = (
        settings.dlib_predictor_path.stat().st_size
        if dlib_ok
        else 0
    )

    print(f"\n质量修复模式 — 缺少 {len(missing)} 个 checkpoint:")
    for rel, path in missing:
        print(f"  - {rel}  ({path})")

    print(f"\ndlib 预测器: {settings.dlib_predictor_path}")
    print(f"  exists: {dlib_ok}")
    if dlib_ok:
        print(f"  size:   {dlib_size} bytes ({dlib_size / (1024 * 1024):.1f} MB)")
        if dlib_size < 90 * 1024 * 1024:
            print("  WARN: file too small — may be incomplete or .bz2 not extracted")
            dlib_ok = False

    if missing:
        print("\n权重: python model/scripts/download_official_checkpoints.ps1 -SkipDownload")
        sys.exit(1)
    if not dlib_ok:
        print("\ndlib: python model/scripts/download_dlib_predictor.py")
        print("  (need ~100MB .dat file, NOT pip package alone)")
        sys.exit(1)

    try:
        import dlib

        dlib.shape_predictor(str(settings.dlib_predictor_path))
        print("  dlib load test: OK")
    except Exception as exc:
        print(f"  dlib load test FAILED: {exc}")
        sys.exit(1)

    print("\n权重与 dlib 已就绪，可启动推理服务。")


if __name__ == "__main__":
    main()
