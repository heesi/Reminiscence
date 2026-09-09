"""dlib 检测器与 68 点 landmark 预测器 — 进程内单例。

shape_predictor 路径来自 Settings.dlib_predictor_path（可用 DLIB_PREDICTOR_PATH 覆盖）。
首次调用时加载，后续 stage 复用同一实例。
"""

from __future__ import annotations

import dlib

from model.core.settings import get_settings

_detector = None
_predictor = None


def get_face_detector():
    global _detector
    if _detector is None:
        _detector = dlib.get_frontal_face_detector()
    return _detector


def get_landmark_predictor():
    global _predictor
    if _predictor is None:
        settings = get_settings()
        path = settings.dlib_predictor_path
        if not path.is_file():
            raise FileNotFoundError(
                "dlib shape predictor not found: %s\n"
                "Run: python model/scripts/download_dlib_predictor.py\n"
                "Or set DLIB_PREDICTOR_PATH to the .dat file (not .bz2)."
                % path
            )
        _predictor = dlib.shape_predictor(str(path))
    return _predictor
