#!/usr/bin/env python
"""Download and verify dlib shape_predictor_68_face_landmarks.dat."""

from __future__ import annotations

import bz2
import sys
import urllib.request
from pathlib import Path

URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
DEFAULT_DIR = Path.home() / ".dlib"
DAT_NAME = "shape_predictor_68_face_landmarks.dat"
# Official .dat is ~99.7 MB
MIN_DAT_BYTES = 90 * 1024 * 1024


def verify_dat(path: Path) -> None:
    if not path.is_file():
        raise SystemExit("Missing file: %s" % path)
    size = path.stat().st_size
    print("File: %s" % path)
    print("Size: %s bytes (%.2f MB)" % (size, size / (1024 * 1024)))
    if size < MIN_DAT_BYTES:
        raise SystemExit(
            "File too small (%s bytes). Likely incomplete or still a .bz2 rename.\n"
            "Delete it and re-run this script, or decompress .bz2 properly."
            % size
        )
    try:
        import dlib
    except ImportError as exc:
        raise SystemExit("dlib Python package not installed: %s" % exc) from exc
    print("Loading with dlib.shape_predictor ...")
    dlib.shape_predictor(str(path))
    print("OK: dlib can open the predictor.")


def main() -> None:
    dest_dir = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else DEFAULT_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    dat_path = dest_dir / DAT_NAME
    bz2_path = dest_dir / (DAT_NAME + ".bz2")

    if dat_path.is_file() and dat_path.stat().st_size >= MIN_DAT_BYTES:
        print("Already present:")
        verify_dat(dat_path)
        return

    if dat_path.is_file():
        print("Removing invalid/incomplete file: %s" % dat_path)
        dat_path.unlink()

    print("Download: %s" % URL)
    print("  -> %s" % bz2_path)
    urllib.request.urlretrieve(URL, bz2_path)

    print("Extract -> %s" % dat_path)
    with bz2.open(bz2_path, "rb") as src, open(dat_path, "wb") as dst:
        dst.write(src.read())
    bz2_path.unlink(missing_ok=True)

    verify_dat(dat_path)


if __name__ == "__main__":
    main()
