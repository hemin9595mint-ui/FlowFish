from pathlib import Path

import cv2
import numpy as np

from .attention import FishDiffAttention
from flowfish_assets import private_file


def load_background(path=None):
    path = Path(path) if path is not None else private_file("sonar_preprocessing/prev.png")
    raw = np.fromfile(path, dtype=np.uint8)
    background = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if background is None:
        raise ValueError(f"无法读取参考背景 {path}")
    return background
