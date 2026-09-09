# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Pack image folders into .bigfile format for Global training."""

from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path

from model.train.global_train.data.image_list import make_dataset

DEFAULT_FOLDERS = ("VOC", "Real_L_old", "Real_RGB_old")
BIGFILE_NAMES = {
    "VOC": "VOC_RGB_JPEGImages.bigfile",
    "Real_L_old": "Real_L_old.bigfile",
    "Real_RGB_old": "Real_RGB_old.bigfile",
}
DEFAULT_VOC_BIGFILE = BIGFILE_NAMES["VOC"]


def pack_images(image_dir: Path, out_file: Path) -> int:
    """Pack all images under image_dir into one .bigfile."""
    image_lists = make_dataset(str(image_dir))
    image_lists.sort()
    if not image_lists:
        raise FileNotFoundError(
            "No images found under %s (supported: jpg/jpeg/png/bmp/tiff/ppm)"
            % image_dir
        )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "wb") as wfid:
        wfid.write(struct.pack("i", len(image_lists)))
        for i, img_path in enumerate(image_lists):
            img_name = os.path.basename(img_path)
            img_name_bytes = img_name.encode("utf-8")
            wfid.write(struct.pack("i", len(img_name_bytes)))
            wfid.write(img_name_bytes)
            with open(img_path, "rb") as img_fid:
                img_bytes = img_fid.read()
            wfid.write(struct.pack("i", len(img_bytes)))
            wfid.write(img_bytes)
            if i % 1000 == 0:
                print("write %d images done" % i)
    return len(image_lists)


def pack_folder(indir: Path, folder_name: str, out_file: Path) -> int:
    """Pack indir/folder_name/ into out_file."""
    return pack_images(indir / folder_name, out_file)


def _ensure_repo_root() -> None:
    """Hint when `model` package is not importable (wrong cwd or missing repo root on PYTHONPATH)."""
    try:
        import model  # noqa: F401
    except ModuleNotFoundError:
        root_hint = Path(__file__).resolve().parents[4]
        print(
            "Cannot import package `model`. Run from reminiscence repo root, e.g.:\n"
            "  cd %s\n"
            "  python -m model.train.global_train.data.create_bigfile ...\n"
            "Or: python model/scripts/pack_global_bigfile.py ..."
            % root_hint,
            file=sys.stderr,
        )
        raise


def main() -> None:
    _ensure_repo_root()

    parser = argparse.ArgumentParser(
        description="Pack image folders into .bigfile for Global training"
    )
    parser.add_argument(
        "--indir",
        type=str,
        default=None,
        help="Root dir containing VOC/, Real_L_old/, etc. (multi-folder mode)",
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default=None,
        help="Single folder of images (jpg/png/...); no VOC/ subfolder required",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Output directory for .bigfile; defaults to indir or image_dir parent",
    )
    parser.add_argument(
        "--bigfile_name",
        type=str,
        default=DEFAULT_VOC_BIGFILE,
        help="Output filename when using --image_dir (default: VOC_RGB_JPEGImages.bigfile)",
    )
    parser.add_argument(
        "--folders",
        type=str,
        nargs="+",
        default=list(DEFAULT_FOLDERS),
        help="Subfolder names under --indir to pack (multi-folder mode)",
    )
    args = parser.parse_args()

    if args.image_dir:
        image_dir = Path(args.image_dir).resolve()
        if not image_dir.is_dir():
            raise SystemExit("Not a directory: %s" % image_dir)
        outdir = (
            Path(args.outdir).resolve()
            if args.outdir
            else image_dir.parent
        )
        out_file = outdir / args.bigfile_name
        count = pack_images(image_dir, out_file)
        print("packed %s -> %s (%d images)" % (image_dir, out_file, count))
        return

    if not args.indir:
        parser.error("Provide --image_dir (one folder of photos) or --indir (multi-folder layout)")

    indir = Path(args.indir).resolve()
    outdir = Path(args.outdir).resolve() if args.outdir else indir

    for folder in args.folders:
        folder_path = indir / folder
        if not folder_path.is_dir():
            print("skip (missing folder): %s" % folder_path)
            continue
        bigfile_name = BIGFILE_NAMES.get(folder, "%s.bigfile" % folder)
        out_file = outdir / bigfile_name
        count = pack_folder(indir, folder, out_file)
        print("packed %s -> %s (%d images)" % (folder, out_file, count))


if __name__ == "__main__":
    main()
