from pathlib import Path

import cv2
import numpy as np
import torch

from sonar_preprocessing import FishDiffAttention
from flowfish_assets import private_file, read_private_json
from .models.experimental import attempt_load
from .utils.augmentations import letterbox
from .utils.general import check_img_size, non_max_suppression, scale_boxes


class FishDetector:
    def __init__(self, weights=None, device="cpu", imgsz=None, conf=None, iou=None):
        if any(value is None for value in (imgsz, conf, iou)):
            defaults = read_private_json("detector.json")["inference"]
            imgsz = defaults["imgsz"] if imgsz is None else imgsz
            conf = defaults["confidence"] if conf is None else conf
            iou = defaults["iou"] if iou is None else iou
        if weights is None:
            paper_path = private_file("weights/flowfish_paper.pt")
            path = paper_path if paper_path.is_file() else private_file("weights/fish_ecrm.pt")
        else:
            path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(f"Missing detection checkpoint: {path}")
        if not 0 <= conf <= 1 or not 0 <= iou <= 1 or imgsz <= 0:
            raise ValueError("imgsz must be positive and conf/iou must be in [0, 1]")
        device = str(device)
        if device in ("", "auto"):
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(f"cuda:{device}" if device.isdecimal() else device)
        self.model = attempt_load(str(path.resolve()), device=self.device, fuse=False)
        self.names = self.model.names
        self.stride = int(self.model.stride.max())
        self.imgsz = check_img_size(imgsz, s=self.stride)
        self.conf, self.iou = conf, iou
        self.filter = None
        self.paper_model = self.model.uses_dfem
        self.has_filter = self.paper_model or isinstance(self.model.model[0], FishDiffAttention)

    def _input(self, frame):
        image, ratio, padding = letterbox(frame, self.imgsz, auto=True, stride=self.stride)
        rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
        tensor = torch.from_numpy(rgb).to(self.device).float().div_(255).unsqueeze(0)
        return tensor, ratio, padding

    @torch.inference_mode()
    def predict(self, frame_bgr, reference_bgr=None):
        if self.paper_model and reference_bgr is None:
            raise ValueError("This DFEM checkpoint requires a fish-free reference image")
        for image in [frame_bgr] if reference_bgr is None else [frame_bgr, reference_bgr]:
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
                raise ValueError("Expected a nonempty uint8 BGR image")
        inputs, ratio, padding = self._input(frame_bgr)
        image_shape = inputs.shape[2:]
        if reference_bgr is not None:
            if reference_bgr.shape != frame_bgr.shape:
                h, w = frame_bgr.shape[:2]
                reference_bgr = cv2.resize(reference_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
            ref, _, _ = self._input(reference_bgr)
            inputs = torch.cat([ref, inputs], dim=1)
            if not self.has_filter:
                if self.filter is None:
                    self.filter = FishDiffAttention().to(self.device).eval()
                inputs = self.filter(inputs)
        predictions = self.model(inputs)
        det = non_max_suppression(predictions, self.conf, self.iou)[0]
        if len(det):
            scale_boxes(image_shape, det[:, :4], frame_bgr.shape, ratio_pad=(ratio, padding))
        return det.cpu().numpy().astype(np.float32, copy=False)
