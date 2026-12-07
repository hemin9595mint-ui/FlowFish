import csv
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


def load_backgrounds(path, images):
    if path is None or Path(path).suffix.lower() != ".csv":
        return [load_background(path)] * len(images)
    manifest = Path(path).resolve()
    mapping = {}
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        if not {"image", "reference"}.issubset(rows.fieldnames or []):
            raise ValueError(f"{manifest} requires image and reference columns")
        for row in rows:
            image, reference = row["image"], row["reference"]
            if not image or not reference:
                raise ValueError(f"Missing image or reference at {manifest}, line {rows.line_num}")
            image = (manifest.parent / image).resolve()
            if image in mapping:
                raise ValueError(f"Duplicate image in {manifest}: {image}")
            mapping[image] = (manifest.parent / reference).resolve()
    decoded = {}
    backgrounds = []
    for image in images:
        image = Path(image).resolve()
        if image not in mapping:
            raise ValueError(f"No fish-free reference listed for {image} in {manifest}")
        reference = mapping[image]
        if reference not in decoded:
            decoded[reference] = load_background(reference)
        backgrounds.append(decoded[reference])
    return backgrounds
