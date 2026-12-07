import cv2
import numpy as np
import torch

from flowfish_assets import private_file, read_private_json
from .flow import apply_flow_prior, box_motion_support, compute_flow, displacement_field, mean_motion_support
from .reid_model import Net
from .sort.detection import Detection
from .sort.nn_matching import NearestNeighborDistanceMetric
from .sort.preprocessing import non_max_suppression
from .sort.tracker import Tracker


class FlowTracker:

    def __init__(self, checkpoint=None, device="cpu", min_confidence=None, association_mode=None):
        self.settings = read_private_json("tracking.json")
        self.association = self.settings["association"]
        self.association_mode = self.association.get("mode", "paper") if association_mode is None else association_mode
        if self.association_mode not in {"paper", "legacy"}:
            raise ValueError("Association mode must be 'paper' or 'legacy'")
        if checkpoint is None:
            checkpoint = private_file("weights/ckpt.t7")
        device_name = str(device)
        if device_name in ("", "auto"):
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        if device_name.isdecimal():
            device_name = f"cuda:{device_name}"
        self.device = torch.device(device_name)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.net = Net(reid=True)
        self.net.load_state_dict(weights.get("net_dict", weights))
        self.net.to(self.device)
        if self.association_mode == "paper":
            self.net.eval()
        self.min_confidence = self.association["min_confidence"] if min_confidence is None else min_confidence
        self.reset()

    def reset(self):
        self.previous = None
        cfg = self.association
        metric = NearestNeighborDistanceMetric("cosine", cfg["matching_threshold"], cfg["feature_budget"])
        weights = cfg.get("weights", (1 / 3, 1 / 3, 1 / 3)) if self.association_mode == "paper" else None
        self.tracker = Tracker(metric, cfg["max_iou_distance"], cfg["max_age"], cfg["n_init"],
                               weights, cfg.get("joint_threshold"))

    @property
    def observations(self):
        return [(t.track_id, *t.observed_center, t.is_confirmed())
                for t in self.tracker.tracks if t.time_since_update == 0]

    @torch.no_grad()
    def _features(self, frame, boxes):
        height, width = frame.shape[:2]
        crops = []
        for x1, y1, x2, y2 in boxes.astype(int):
            crop = frame[y1:min(y2, height - 1), x1:min(x2, width - 1)]
            crops.append(cv2.resize(crop.astype(np.float32) / 255.0, (64, 128)))
        batch = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2)
        mean = batch.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = batch.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return self.net(((batch - mean) / std).contiguous().to(self.device)).cpu().numpy()

    def update(self, frame, detections):
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("FlowTracker expects a uint8 BGR frame")
        height, width = frame.shape[:2]
        if self.previous is not None and self.previous.shape != frame.shape:
            self.reset()
        rows = np.asarray(detections, dtype=np.float32)
        if rows.size == 0:
            rows = np.empty((0, 6), dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] != 6:
            raise ValueError("Expected detections of shape (N, 6)")
        rows = rows[np.isfinite(rows).all(axis=1)]
        boxes = rows[:, :4].copy()
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
        valid = ((boxes[:, 2] - boxes[:, 0] >= self.association["min_box_width"])
                 & (boxes[:, 3] - boxes[:, 1] >= self.association["min_box_height"]))
        boxes, scores, classes = boxes[valid], rows[valid, 4], rows[valid, 5]

        field = None
        ranking = scores
        if self.previous is not None and len(boxes):
            flow_cfg = self.settings["flow"]
            if self.association_mode == "paper":
                field = displacement_field(self.previous, frame, flow_cfg["scale"], flow_cfg["farneback"])
                support = mean_motion_support(boxes, field)
                boost = self.settings.get("gate", {}).get("flow_conf_boost", 0)
                ranking = scores + boost * support * (1 - scores)
            else:
                magnitude, mask = compute_flow(self.previous, frame, **flow_cfg)
                support = box_motion_support(boxes, magnitude, mask, width, height, self.settings["inner_ratio"])
                boxes, scores, classes, _ = apply_flow_prior(boxes, scores, classes, support, **self.settings["gate"])
                ranking = scores

        measurements = []
        if len(boxes):
            features = self._features(frame, boxes)
            tlwh = boxes.copy()
            tlwh[:, 2:] -= tlwh[:, :2]
            eligible = np.flatnonzero(scores > self.min_confidence)
            keep = non_max_suppression(tlwh[eligible], self.association["nms_overlap"], ranking[eligible])
            measurements = [Detection(tlwh[i], scores[i], classes[i], features[i])
                            for i in eligible[keep]]

        self.tracker.predict(field)
        self.tracker.update(measurements)
        self.previous = frame.copy()
        confirmed = []
        for track in self.tracker.tracks:
            if track.is_confirmed() and track.time_since_update <= 1:
                x1, y1, x2, y2 = track.to_tlbr().astype(int)
                confirmed.append([max(x1, 0), max(y1, 0), min(x2, width - 1),
                                  min(y2, height - 1), track.cls, track.track_id])
        return np.asarray(confirmed, dtype=np.int32).reshape(-1, 6)
