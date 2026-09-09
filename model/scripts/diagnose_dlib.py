#!/usr/bin/env python
"""Diagnose dlib shape_predictor path, size, and load test."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.core.settings import get_settings  # noqa: E402

MIN_BYTES = 90 * 1024 * 1024


def main() -> None:
    settings = get_settings()
    path = settings.dlib_predictor_path
    env_override = os.getenv("DLIB_PREDICTOR_PATH")

    print("=== dlib predictor diagnostics ===")
    print("Python:        %s" % sys.executable)
    print("USERPROFILE:   %s" % os.getenv("USERPROFILE"))
    print("Path.home():   %s" % Path.home())
    print("DLIB_PREDICTOR_PATH env: %s" % (env_override or "(not set)"))
    print("Settings path: %s" % path)
    print()

    if not path.is_file():
        print("FAIL: file does not exist at settings path.")
        alt = Path.home() / ".dlib" / "shape_predictor_68_face_landmarks.dat"
        print("Also check: %s exists=%s" % (alt, alt.is_file()))
        sys.exit(1)

    size = path.stat().st_size
    print("File size:     %s bytes (%.2f MB)" % (size, size / (1024 * 1024)))
    if size < MIN_BYTES:
        print("FAIL: file too small — incomplete or .bz2 renamed without extract.")
        sys.exit(1)

    with open(path, "rb") as f:
        head = f.read(16)
    print("First bytes:   %s" % head[:8].hex())

    try:
        import dlib
    except ImportError as exc:
        print("FAIL: cannot import dlib in THIS python: %s" % exc)
        sys.exit(1)

    print("dlib version:  %s" % getattr(dlib, "__version__", "unknown"))
    print("Loading dlib.shape_predictor ...")
    try:
        dlib.shape_predictor(str(path))
    except Exception as exc:
        print("FAIL: dlib.shape_predictor raised: %s" % exc)
        print("Try re-download: python model/scripts/download_dlib_predictor.py")
        sys.exit(1)

    print("OK: dlib can open the predictor.")
    print()
    print("If uvicorn still fails, restart it in THIS same environment:")
    print("  uvicorn model.api.main:app --reload --host 0.0.0.0 --port 8000")


if __name__ == "__main__":
    main()
