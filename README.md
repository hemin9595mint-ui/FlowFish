# Flowfish · Sonar Fish Detection and Tracking · 声呐鱼体检测与跟踪

[English](#english) · [简体中文](#简体中文)

![Sonar data collection, annotation, training and on-board deployment / 声呐数据采集、标注、训练与船载部署](docs/workflow.png)

*The research workflow spans sonar acquisition, detection dataset preparation, model training, and on-board deployment. This repository provides the labeled sample, training and evaluation code, and inference on recorded sonar data.*

*研究流程包括声呐数据采集、检测数据集制作、模型训练和船载部署。本仓库提供带标签的检测样例、训练与验证代码，以及对已采集声呐数据进行检测和跟踪的入口。*

## English

Flowfish detects fish in imaging sonar frames and assigns track IDs across a sequence. A single call to the detector applies both fixed-background filtering and environmental interference suppression. The tracker then associates detections across frames.

### How a frame is processed

1. **Reference filtering.** FishDiff compares the smoothed image gradients of the current frame with those of a fixed background from the same sonar view. It uses the difference to weight the current frame.
2. **Fish detection.** Inside YOLOv5, the Echo Cluster Residual Module (ECRM) uses local echo statistics at several spatial scales to distinguish clustered echoes from isolated speckle. The detector returns fish boxes and confidence scores in the original image coordinates.
3. **Tracking.** Farnebäck optical flow between consecutive **original** frames estimates motion inside each detection box. DeepSORT combines the resulting detections with appearance features and a motion model to assign track IDs.

### Sample dataset

The [public sample](dataset_sample/) contains frames from four sonar recordings and preserves their original training and validation assignments.

| Split | Images | Fish boxes | Files |
| --- | ---: | ---: | --- |
| Training | 74 | 1,099 | [Images](dataset_sample/images/train/) · [Labels](dataset_sample/labels/train/) |
| Validation | 26 | 427 | [Images](dataset_sample/images/val/) · [Labels](dataset_sample/labels/val/) |
| **Total** | **100** | **1,526** | |

Each JPG has a TXT file of the same stem. Each row describes one fish in YOLO format `class_id x_center y_center width height`. Class `0` means fish. Horizontal coordinates and box widths are fractions of the image width. Vertical coordinates and box heights are fractions of its height. The sample supports detection experiments. Tracking evaluation requires consecutive frames with ground-truth track IDs.

### Install and run

Run the commands from the repository root. The code has been tested with Python 3.10, PyTorch 2.1.1 and torchvision 0.16.1.

```shell
python -m pip install -r requirements.txt
python run.py --help
```

**Local resources.** Inference requires detector and tracker settings, compatible YOLOv5 and DeepSORT checkpoints, and a reference background. These resources are stored separately from the public release. The entry point searches for a folder named `Flowfish-private` one or two levels above the repository. For another location, set its path in PowerShell.

```powershell
$env:FLOWFISH_ASSETS = "D:\local-assets"
```

With the resources in place, run detection on a public sample image.

```shell
python run.py --source dataset_sample/images/val/fish_075.jpg --device cpu
```

For tracking, pass a video, an ordered directory of consecutive frames, or a MOT sequence directory containing `img1/` to `--source`. To use the sequence specified in the local settings, run `python run.py`. Use `--background` for a reference from a different sonar view, `--weights` for the detector checkpoint, and `--reid-weights` for the appearance checkpoint.

Results go to `runs/<input-name>/` under the local resource directory, or to the root set by `--output`. `detections.csv` records each frame's boxes and confidence scores. `tracks.txt` stores confirmed tracks in ten-column MOT format. The overlay is saved as `annotated.mp4` for a sequence or `annotated.jpg` for a single image.

### Train and evaluate

Prepare a local YOLO dataset descriptor. For the public sample, point its dataset root to `dataset_sample/`, use `images/train` and `images/val` as the two splits, and define class `0` as `fish`. The following PowerShell example enables FishDiff for both training and validation. Replace the paths with your local files. Use `FISH_PREV` to select a different reference background.

```powershell
$env:FISHDIFF = "1"
python -m sonar_detection.train --data "D:\local-data\fish.yaml" --hyp "D:\local-data\hyp.yaml" --weights "D:\local-models\detector.pt"
python -m sonar_detection.val --data "D:\local-data\fish.yaml" --weights "D:\local-models\best.pt"
```

### Licenses and credits

Third-party terms and upstream credits are provided with the respective modules. See the [detector license](sonar_detection/LICENSE), [detector credits](sonar_detection/NOTICE), [tracker license](sonar_tracking/LICENSE), and [tracker credits](sonar_tracking/NOTICE).

## 简体中文

Flowfish 从成像声呐帧中检测鱼体，并为序列中持续出现的鱼体分配轨迹 ID。一次检测调用会依次完成固定背景滤波和环境干扰抑制，随后由跟踪器关联相邻帧中的目标。

### 一帧声呐图像如何处理

1. **参考背景滤波。** FishDiff 比较当前帧与同一机位固定背景的平滑梯度，根据梯度差对当前帧加权。
2. **鱼体检测。** YOLOv5 内部的回波聚集残差模块（ECRM）在多个空间尺度上统计局部回波，用于区分聚集回波和孤立散斑。检测器返回原图坐标系中的鱼体框和置信度。
3. **跨帧跟踪。** Farnebäck 光流使用相邻两帧的**原始图像**估计各检测框内的运动。DeepSORT 再结合检测结果、外观特征和运动模型，为鱼体分配轨迹 ID。

### 公开数据样例

[公开样例](dataset_sample/)取自 4 段声呐录像，保留了所选图片在原数据集中的训练或验证归属。

| 划分 | 图像数 | 鱼体框数 | 文件 |
| --- | ---: | ---: | --- |
| 训练集 | 74 | 1,099 | [图像](dataset_sample/images/train/) · [标签](dataset_sample/labels/train/) |
| 验证集 | 26 | 427 | [图像](dataset_sample/images/val/) · [标签](dataset_sample/labels/val/) |
| **合计** | **100** | **1,526** | |

每张 JPG 对应一个同名 TXT 文件。每行表示一条鱼，按 YOLO 格式记录 `class_id x_center y_center width height`。类别 `0` 表示鱼体。横向中心坐标和框宽按图像宽度归一化，纵向中心坐标和框高按图像高度归一化。这组样例用于目标检测实验。评估跟踪效果需要连续帧和真实轨迹 ID。

### 安装与运行

在项目根目录执行以下命令。代码已在 Python 3.10、PyTorch 2.1.1 和 torchvision 0.16.1 环境下验证。

```shell
python -m pip install -r requirements.txt
python run.py --help
```

**本地资源。** 推理需要检测与跟踪配置、兼容的 YOLOv5 检测权重和 DeepSORT 外观特征权重，以及参考背景图。这些资源独立于公开仓库存放。入口会在仓库的上一级和上两级目录中查找 `Flowfish-private`。如果资源位于其他位置，可在 PowerShell 中设置资源路径。

```powershell
$env:FLOWFISH_ASSETS = "D:\local-assets"
```

准备好资源后，可用公开样例中的一张图片运行检测。

```shell
python run.py --source dataset_sample/images/val/fish_075.jpg --device cpu
```

跟踪鱼体时，将 `--source` 指向视频、按帧编号排列的连续图像目录，或含 `img1/` 的 MOT 序列目录。直接运行 `python run.py` 会处理本地配置指定的序列。更换声呐视角时，用 `--background` 指定相应的参考背景。用 `--weights` 和 `--reid-weights` 可分别指定检测权重和外观特征权重。

结果默认保存在本地资源目录的 `runs/<输入名>/`，也可通过 `--output` 指定输出根目录。`detections.csv` 记录逐帧检测框和置信度，`tracks.txt` 以 MOT 十列格式保存已确认的轨迹。序列的标注视频保存为 `annotated.mp4`，单张图片的标注结果保存为 `annotated.jpg`。

### 训练与验证

在本地准备 YOLO 数据集描述文件。使用公开样例时，将数据集根目录指向 `dataset_sample/`，训练和验证路径分别设为 `images/train` 和 `images/val`，类别 `0` 的名称设为 `fish`。以下 PowerShell 示例为训练和验证同时启用 FishDiff。请将命令中的路径换成本地文件路径。需要更换参考背景时，可设置 `FISH_PREV`。

```powershell
$env:FISHDIFF = "1"
python -m sonar_detection.train --data "D:\local-data\fish.yaml" --hyp "D:\local-data\hyp.yaml" --weights "D:\local-models\detector.pt"
python -m sonar_detection.val --data "D:\local-data\fish.yaml" --weights "D:\local-models\best.pt"
```

### 许可证与来源

第三方代码的许可条款和上游署名见对应模块的文件。[检测模块许可证](sonar_detection/LICENSE) · [检测模块来源](sonar_detection/NOTICE) · [跟踪模块许可证](sonar_tracking/LICENSE) · [跟踪模块来源](sonar_tracking/NOTICE)
