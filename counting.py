import argparse
import csv
import math
from pathlib import Path


class TrackCrossings:
    def __init__(self, center):
        self.origin = center
        self.moving = False
        self.frame = None
        self.previous = center
        self.side = 0
        self.touched = False
        self.pending = []


class LineCounter:
    def __init__(self, line, size, min_displacement):
        if len(line) != 4 or not all(0 <= v <= 1 for v in line):
            raise ValueError("Line endpoints must be normalized to [0, 1]")
        if not 0 < min_displacement <= 1:
            raise ValueError("Minimum displacement must be in (0, 1]")
        width, height = size
        x1, y1, x2, y2 = line
        self.start = (x1 * (width - 1), y1 * (height - 1))
        self.vector = ((x2 - x1) * (width - 1), (y2 - y1) * (height - 1))
        self.length = math.hypot(*self.vector)
        if self.length == 0:
            raise ValueError("The counting line must have two distinct image points")
        self.minimum = min_displacement * math.hypot(width - 1, height - 1)
        self.states = {}
        self.events = []

    def _line_coordinates(self, center):
        x = center[0] - self.start[0]
        y = center[1] - self.start[1]
        dx, dy = self.vector
        side = (dx * y - dy * x) / self.length
        along = (dx * x + dy * y) / self.length
        return (0.0 if abs(side) < 1e-8 else side), along

    def update(self, frame, observations):
        for track_id, x, y, confirmed in observations:
            center = (float(x), float(y))
            if track_id not in self.states:
                self.states[track_id] = TrackCrossings(center)
            state = self.states[track_id]
            distance, along = self._line_coordinates(center)
            side = (distance > 0) - (distance < 0)
            if state.frame != frame - 1:
                state.side = 0
                state.touched = False
            else:
                previous_distance, previous_along = self._line_coordinates(state.previous)
                if distance == previous_distance == 0:
                    if min(along, previous_along) <= self.length and max(along, previous_along) >= 0:
                        state.touched = True
                elif distance == 0:
                    state.touched = 0 <= along <= self.length
                elif side and state.side and side != state.side:
                    if previous_distance:
                        fraction = previous_distance / (previous_distance - distance)
                        intercept = previous_along + fraction * (along - previous_along)
                        state.touched = 0 <= intercept <= self.length
                    if state.touched:
                        state.pending.append((frame, track_id))
            if side:
                state.side = side
                state.touched = False
            state.previous = center
            state.frame = frame
            state.moving = state.moving or math.dist(state.origin, center) >= self.minimum
            if confirmed and state.moving and state.pending:
                self.events.extend(state.pending)
                state.pending.clear()

    def write(self, path):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame", "track_id"])
            writer.writerows(sorted(self.events))


def evaluate_counts(manifest):
    sequences = set()
    gt_total = pred_total = absolute_error = squared_error = 0
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"sequence", "gt_count", "crossings_file"}.issubset(reader.fieldnames or ()):
            raise ValueError("Expected manifest columns: sequence,gt_count,crossings_file")
        files = set()
        for row in reader:
            sequence = row["sequence"].strip()
            if not sequence or sequence in sequences:
                raise ValueError(f"Empty or duplicate sequence at manifest line {reader.line_num}")
            sequences.add(sequence)
            gt = int(row["gt_count"])
            if gt < 0:
                raise ValueError(f"Negative ground-truth count for {sequence}")
            path = (manifest.parent / row["crossings_file"]).resolve()
            if path in files:
                raise ValueError(f"Duplicate crossing file for {sequence}: {path}")
            files.add(path)
            with path.open(newline="", encoding="utf-8-sig") as predictions:
                events = csv.DictReader(predictions)
                if not {"frame", "track_id"}.issubset(events.fieldnames or ()):
                    raise ValueError(f"Expected crossing event file for {sequence}: {path}")
                seen = set()
                for event in events:
                    key = (int(event["frame"]), int(event["track_id"]))
                    if min(key) < 1 or key in seen:
                        raise ValueError(f"Invalid or duplicate crossing for {sequence}: {key}")
                    seen.add(key)
            pred = len(seen)
            gt_total += gt
            pred_total += pred
            absolute_error += abs(pred - gt)
            squared_error += (pred - gt) ** 2
    clips = len(sequences)
    if not clips:
        raise ValueError("The manifest contains no sequences")
    return clips, gt_total, pred_total, absolute_error / clips, math.sqrt(squared_error / clips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate observed crossings against per-sequence counts")
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    clips, gt, pred, mae, rmse = evaluate_counts(args.manifest)
    print(f"Clips={clips}  GT={gt}  Pred={pred}  MAE={mae:.4f}  RMSE={rmse:.4f}")
