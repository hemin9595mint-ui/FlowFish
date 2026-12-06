import argparse
import configparser
import csv
import math
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from flowfish_assets import private_file, read_private_json

IMAGE_TYPES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Flowfish 声呐鱼体检测与光流跟踪")
    parser.add_argument("--source", type=Path,
                        help="视频、单张图片、连续帧目录或含 img1 的 MOT 序列目录")
    parser.add_argument("--output", type=Path, default=private_file("runs"),
                        help="结果根目录，每次运行创建一个子目录")
    parser.add_argument("--weights", type=Path, help="鱼体检测权重，默认从本地资源目录读取")
    parser.add_argument("--reid-weights", type=Path, help="DeepSORT 外观特征权重")
    parser.add_argument("--background", type=Path, help="FishDiff 参考背景图，默认从本地资源目录读取")
    parser.add_argument("--device", default="auto", help="auto、cpu 或 CUDA 设备编号，如 0")
    parser.add_argument("--imgsz", type=int, help="覆盖本地 YOLO 推理分辨率")
    parser.add_argument("--conf", type=float, help="覆盖本地 YOLO 检测置信度阈值")
    parser.add_argument("--iou", type=float, help="覆盖本地 YOLO 非极大值抑制 IoU 阈值")
    parser.add_argument("--fps", type=float, help="输出帧率，默认读取视频或 MOT 的帧率")
    args = parser.parse_args()
    if ((args.imgsz is not None and args.imgsz <= 0)
            or any(v is not None and not 0 <= v <= 1 for v in (args.conf, args.iou))):
        parser.error("imgsz 须大于 0，conf 和 iou 须位于 [0, 1]")
    if args.fps is not None and not (math.isfinite(args.fps) and args.fps > 0):
        parser.error("fps 须为正数")
    if args.source is None:
        try:
            args.source = private_file(read_private_json("detector.json")["default_source"])
        except (FileNotFoundError, KeyError) as exc:
            parser.error(f"请提供 --source，或在本地 detector.json 中配置 default_source。{exc}")
    return args


def read_image(path):
    import cv2
    import numpy as np

    data = np.fromfile(path, dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if frame is None:
        raise ValueError(f"无法读取图像 {path}")
    return frame


def natural_name(path):
    return [int(part) if part.isdigit() else part.casefold()
            for part in re.split(r"(\d+)", path.name)]


@contextmanager
def open_sequence(source):
    import cv2

    if source.is_dir():
        folder = source / "img1" if (source / "img1").is_dir() else source
        files = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES),
                       key=natural_name)
        if not files:
            raise ValueError(f"目录中没有可读的序列图像 {folder}")
        info = configparser.ConfigParser()
        info.read(folder.parent / "seqinfo.ini", encoding="utf-8-sig")
        fps = info.getfloat("Sequence", "frameRate", fallback=25.0)
        yield ((read_image(p) for p in files), fps, False)
        return
    if not source.is_file():
        raise FileNotFoundError(f"找不到输入 {source}")
    if source.suffix.lower() in IMAGE_TYPES:
        yield (iter([read_image(source)]), 1.0, True)
        return

    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise ValueError(f"无法打开视频 {source}")

        def frames():
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame

        yield (frames(), cap.get(cv2.CAP_PROP_FPS), False)
    finally:
        cap.release()


def annotate(frame, detections, tracks):
    import cv2

    canvas = frame.copy()
    for x1, y1, x2, y2, conf, _ in detections:
        a, b = (round(float(x1)), round(float(y1))), (round(float(x2)), round(float(y2)))
        cv2.rectangle(canvas, a, b, (0, 180, 255), 1)
        cv2.putText(canvas, f"{conf:.2f}", (a[0], b[1]), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 180, 255), 1, cv2.LINE_AA)
    for x1, y1, x2, y2, _, track_id in tracks:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (45, 230, 65), 2)
        cv2.putText(canvas, f"ID {track_id}", (x1, max(18, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (45, 230, 65), 2, cv2.LINE_AA)
    return canvas


def process(frames, fps, single_image, folder, detector, tracker, reference):
    import cv2

    count = num_detections = 0
    ids = set()
    size = writer = None
    with ExitStack() as stack:
        csv_file = stack.enter_context((folder / "detections.csv").open("w", newline="", encoding="utf-8"))
        detections_csv = csv.writer(csv_file)
        detections_csv.writerow(["frame", "class", "confidence", "x1", "y1", "x2", "y2"])
        mot = stack.enter_context((folder / "tracks.txt").open("w", encoding="utf-8"))
        for count, frame in enumerate(frames, start=1):
            h, w = frame.shape[:2]
            if count == 1:
                size = (w, h)
                if not single_image:
                    writer = cv2.VideoWriter(str(folder / "annotated.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (w + w % 2, h + h % 2))
                    stack.callback(writer.release)
                    if not writer.isOpened():
                        raise OSError(f"无法创建 MP4 文件 {folder}")
            if (w, h) != size:
                raise ValueError(f"序列第 {count} 帧的尺寸与首帧不同")
            detections = detector.predict(frame, reference_bgr=reference)
            tracks = tracker.update(frame, detections)
            num_detections += len(detections)
            for x1, y1, x2, y2, conf, cls in detections:
                detections_csv.writerow([count, int(cls), f"{conf:.6f}",
                                         f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}"])
            for x1, y1, x2, y2, _, track_id in tracks:
                ids.add(int(track_id))
                mot.write(f"{count},{track_id},{x1},{y1},{x2-x1},{y2-y1},1,-1,-1,-1\n")
            canvas = annotate(frame, detections, tracks)
            if writer is None:
                ok, data = cv2.imencode(".jpg", canvas)
                if not ok:
                    raise OSError("无法编码标注图像")
                data.tofile(folder / "annotated.jpg")
            else:
                if w % 2 or h % 2:
                    canvas = cv2.copyMakeBorder(canvas, 0, h % 2, 0, w % 2, cv2.BORDER_CONSTANT)
                writer.write(canvas)
    if not count:
        raise ValueError("没有解码到任何帧")
    return count, num_detections, len(ids)


def main():
    args = parse_args()
    import torch
    from sonar_detection import FishDetector
    from sonar_preprocessing import load_background
    from sonar_tracking import FlowTracker

    device = args.device if args.device != "auto" else ("0" if torch.cuda.is_available() else "cpu")
    reference = load_background(args.background) if args.background else load_background()
    with open_sequence(args.source) as (frames, fps, single_image):
        fps = args.fps or (fps if math.isfinite(fps) and fps > 0 else 25.0)
        detector = FishDetector(weights=args.weights, device=device, imgsz=args.imgsz, conf=args.conf, iou=args.iou)
        options = {"checkpoint": args.reid_weights} if args.reid_weights else {}
        tracker = FlowTracker(device=device, **options)
        args.output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output) as temporary:
            folder = Path(temporary) / "result"
            folder.mkdir()
            count, boxes, ids = process(frames, fps, single_image, folder, detector, tracker, reference)
            name = args.source.resolve().stem
            target = args.output / name
            suffix = 1
            while True:
                if not target.exists():
                    try:
                        folder.rename(target)
                        break
                    except FileExistsError:
                        pass
                suffix += 1
                target = args.output / f"{name}_{suffix}"
    print(f"共 {count} 帧，检测框 {boxes} 个，已确认的轨迹 ID {ids} 个。\n{target.resolve()}")


if __name__ == "__main__":
    main()
