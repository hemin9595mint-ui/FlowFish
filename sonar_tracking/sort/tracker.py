from __future__ import absolute_import
import numpy as np
from . import kalman_filter
from . import linear_assignment
from . import iou_matching
from .track import Track
from ..flow import predict_flow_center


class Tracker:

    def __init__(self, metric, max_iou_distance, max_age, n_init, weights=None, joint_threshold=None):
        self.metric = metric
        self.max_iou_distance = max_iou_distance
        self.max_age = max_age
        self.n_init = n_init
        self.weights = None
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            if (weights.shape != (3,) or not np.isfinite(weights).all() or (weights < 0).any()
                    or weights[:2].sum() <= 0):
                raise ValueError("Association weights require three finite nonnegative values and a nonzero appearance or Kalman weight")
            self.weights = weights
        self.joint_threshold = metric.matching_threshold if joint_threshold is None else float(joint_threshold)
        if not np.isfinite(self.joint_threshold) or self.joint_threshold < 0:
            raise ValueError("Association threshold must be finite and nonnegative")
        self.flow_centers = {}

        self.kf = kalman_filter.KalmanFilter()
        self.tracks = []
        self._next_id = 1

    def predict(self, field=None):
        self.flow_centers = {}
        for track in self.tracks:
            if field is not None:
                predicted = predict_flow_center(track, field)
                if predicted is not None:
                    self.flow_centers[track.track_id] = predicted
            track.predict(self.kf)

    def update(self, detections):
        matches, unmatched_tracks, unmatched_detections = \
            self._match(detections)

        for track_idx, detection_idx in matches:
            self.tracks[track_idx].update(
                self.kf, detections[detection_idx])
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()
        for detection_idx in unmatched_detections:
            self._initiate_track(detections[detection_idx])
        self.tracks = [t for t in self.tracks if not t.is_deleted()]

        active_targets = [t.track_id for t in self.tracks if t.is_confirmed()]
        features, targets = [], []
        for track in self.tracks:
            if not track.is_confirmed():
                continue
            features += track.features
            targets += [track.track_id for _ in track.features]
            track.features = []
        self.metric.partial_fit(
            np.asarray(features), np.asarray(targets), active_targets)

    def _match(self, detections):
        if self.weights is not None:
            eligible = [i for i, t in enumerate(self.tracks) if t.time_since_update <= self.max_age]
            expired = [i for i, t in enumerate(self.tracks) if t.time_since_update > self.max_age]
            matches, unmatched_tracks, unmatched_detections = linear_assignment.min_cost_matching(
                self._joint_cost, self.joint_threshold, self.tracks, detections,
                track_indices=eligible, prioritize_feasible=True)
            return matches, expired + list(unmatched_tracks), unmatched_detections

        def gated_metric(tracks, dets, track_indices, detection_indices):
            features = np.array([dets[i].feature for i in detection_indices])
            targets = np.array([tracks[i].track_id for i in track_indices])
            cost_matrix = self.metric.distance(features, targets)
            cost_matrix = linear_assignment.gate_cost_matrix(
                self.kf, cost_matrix, tracks, dets, track_indices,
                detection_indices)

            return cost_matrix

        confirmed_tracks = [
            i for i, t in enumerate(self.tracks) if t.is_confirmed()]
        unconfirmed_tracks = [
            i for i, t in enumerate(self.tracks) if not t.is_confirmed()]

        matches_a, unmatched_tracks_a, unmatched_detections = \
            linear_assignment.matching_cascade(
                gated_metric, self.metric.matching_threshold, self.max_age,
                self.tracks, detections, confirmed_tracks)

        iou_track_candidates = unconfirmed_tracks + [
            k for k in unmatched_tracks_a if
            self.tracks[k].time_since_update == 1]
        unmatched_tracks_a = [
            k for k in unmatched_tracks_a if
            self.tracks[k].time_since_update != 1]
        matches_b, unmatched_tracks_b, unmatched_detections = \
            linear_assignment.min_cost_matching(
                iou_matching.iou_cost, self.max_iou_distance, self.tracks,
                detections, iou_track_candidates, unmatched_detections)

        matches = matches_a + matches_b
        unmatched_tracks = list(set(unmatched_tracks_a + unmatched_tracks_b))
        return matches, unmatched_tracks, unmatched_detections

    def _joint_cost(self, tracks, detections, track_indices, detection_indices):
        features = np.asarray([detections[i].feature for i in detection_indices])
        measurements = np.asarray([detections[i].to_xyah() for i in detection_indices])
        costs = np.empty((len(track_indices), len(detection_indices)))
        appearance_weight, kalman_weight, flow_weight = self.weights
        for row, track_idx in enumerate(track_indices):
            track = tracks[track_idx]
            samples = self.metric.samples.get(track.track_id, track.features)
            appearance = self.metric.distance_to_samples(samples, features)
            squared_maha = self.kf.gating_distance(track.mean, track.covariance, measurements)
            kalman = squared_maha / kalman_filter.chi2inv95[4]
            costs[row] = appearance_weight * appearance + kalman_weight * kalman
            prediction = self.flow_centers.get(track.track_id)
            if prediction is not None:
                center, size = prediction
                distance = np.linalg.norm(measurements[:, :2] - center, axis=1) / size
                costs[row] += flow_weight * distance
            else:
                costs[row] *= self.weights.sum() / (appearance_weight + kalman_weight)
        return costs

    def _initiate_track(self, detection):
        mean, covariance = self.kf.initiate(detection.to_xyah())
        self.tracks.append(Track(
            mean, covariance, self._next_id, self.n_init, self.max_age,
            detection.feature, detection.cls, detection.mask))
        self._next_id += 1
