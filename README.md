# Flowfish · Sonar Fish Detection and Tracking · 声呐鱼体检测与跟踪

[English](#english) · [简体中文](#简体中文)

![Sonar data collection, annotation, training and on-board deployment / 声呐数据采集、标注、训练与船载部署](docs/workflow.png)

*The research workflow spans sonar acquisition, detection dataset preparation, model training, and on-board deployment. This repository provides the labeled sample, training and evaluation code, and inference on recorded sonar data.*

*研究流程包括声呐数据采集、检测数据集制作、模型训练和船载部署。本仓库提供带标签的检测样例、训练与验证代码，以及对已采集声呐数据进行检测和跟踪的入口。*

## English

FlowFish detects and tracks fish in imaging sonar. The paper model takes a current frame and a fish-free reference from the same sonar view in one detector call. Sequence runs can also record line-crossing events.

### How a frame is processed

1. **Difference Feature Enhancement Module (DFEM).** A shared shallow encoder extracts features from the current frame and reference. The module fuses the current-frame features with their absolute difference from the reference and adds a learned, scaled residual.
2. **Multi-Scale Echo Cluster Consistency Module (MECCM).** At the P2 stage, the detector encodes three local echo-density maps (3, 7 and 15 pixels), their cross-scale persistence, stability and combined consistency. The resulting residual modulates the features used for detection.
3. **Tracking.** Farnebäck flow between consecutive original frames predicts a center from each previous track box. DeepSORT uses a Hungarian assignment with appearance, Kalman and size-normalized flow distances. Following a missed observation, matching uses the available appearance and Kalman cues. The three weights default to equal values and can be set in the local tracker settings (`association.weights`, in that order).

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

For tracking, pass a video, an ordered directory of consecutive frames, or a MOT sequence directory containing `img1/` to `--source`. Use `--background` to supply a fish-free reference for that view. Use `--weights` for a trained detector and `--reid-weights` for the appearance checkpoint. By default the detector looks for `weights/flowfish_paper.pt` under the local resource directory, then falls back to the historical `weights/fish_ecrm.pt` and its original processing. The console identifies the loaded architecture. To replay the previous tracker, pass `--association-mode legacy`.

Results go to `runs/<input-name>/` under the local resource directory, or to the root set by `--output`. `detections.csv` records each frame's boxes and confidence scores. `tracks.txt` stores confirmed tracks in ten-column MOT format. The overlay is saved as `annotated.mp4` for a sequence or `annotated.jpg` for a single image.

### Count and evaluate line crossings

Set the counting segment and movement threshold for the view being evaluated. The example below uses a vertical segment in the middle of the image and a minimum displacement of 2% of the image diagonal. These are example settings. The manuscript does not specify the endpoints or threshold.

```shell
python run.py --source clip.mp4 --background reference.png --count-line 0.5 0 0.5 1 --min-displacement 0.02
python counting.py held_out_sequences.csv
```

Each run writes `crossings.csv` with the frame and track ID for each crossing in either direction. The counter checks consecutive observed centers, retains crossings on tracks that become confirmed, and requires the maximum displacement from the first observed center to meet the specified threshold. A touch without a change of side produces no event.

For evaluation, supply a CSV with columns `sequence,gt_count,crossings_file`, one row per held-out sequence and method run, including sequences with zero events. Use a separate manifest per method. Each row pairs an annotated crossing count with the path to the corresponding run's event file, relative to the manifest or absolute. The evaluator reports the number of sequences, total annotated and predicted counts, and MAE and RMSE over the individual sequence errors.

### Train and evaluate

Prepare a local YOLO dataset descriptor. For the public sample, point its dataset root to `dataset_sample/`, use `images/train` and `images/val` as the two splits, and define class `0` as `fish`. Train the paper architecture with `--paper`. A historical FlowFish P2 checkpoint can initialize compatible layers. The learned DFEM and six-map MECCM require training. Replace the paths below with local files. For multiple sonar views, the training and validation `--background` argument also accepts a private CSV with columns `image,reference` mapping each frame to its fish-free reference. Relative paths are resolved from the CSV's directory.

```powershell
python -m sonar_detection.train --paper --background "D:\local-data\references.csv" --data "D:\local-data\fish.yaml" --hyp "D:\local-data\hyp.yaml" --weights "D:\local-models\fish_ecrm.pt"
python -m sonar_detection.val --background "D:\local-data\references.csv" --data "D:\local-data\fish.yaml" --weights "D:\local-models\best.pt"
```

### Licenses and credits

Third-party terms and upstream credits are provided with the respective modules. See the [detector license](sonar_detection/LICENSE), [detector credits](sonar_detection/NOTICE), [tracker license](sonar_tracking/LICENSE), and [tracker credits](sonar_tracking/NOTICE).

## 简体中文

FlowFish 在成像声呐序列中检测并跟踪鱼体。论文版检测器在一次调用中接收当前帧和同一机位的无鱼参考图，依次完成差异特征增强和多尺度回波一致性建模。处理视频时还可以统计过线事件。

### 一帧声呐图像如何处理

1. **差异特征增强（DFEM）。** 共享的浅层编码器分别提取当前帧和参考图的特征。模块将当前帧特征与两者的绝对差异特征融合，通过可学习的缩放系数将增强量加回当前帧特征。
2. **多尺度回波簇一致性建模（MECCM）。** 检测器在 P2 层计算 3、7、15 三种邻域的回波密度，并将三张密度图与跨尺度持续性、稳定性和综合一致性一起编码，以残差方式增强检测特征。
3. **跨帧跟踪。** Farnebäck 光流从相邻原始帧估计上一帧轨迹框内的平均位移。DeepSORT 结合外观距离、卡尔曼距离和按目标尺度归一化的光流距离进行匈牙利匹配。上一帧缺少观测时，使用外观和卡尔曼信息关联。三项权重默认为等权，可在本地跟踪设置的 `association.weights` 中按上述顺序调整。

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

跟踪鱼体时，将 `--source` 指向视频、按帧编号排列的连续图像目录，或含 `img1/` 的 MOT 序列目录。用 `--background` 指定同一机位的无鱼背景。用 `--weights` 和 `--reid-weights` 分别指定检测权重和外观特征权重。检测器默认优先加载本地资源目录中的 `weights/flowfish_paper.pt`；若缺少该文件，则加载历史权重 `weights/fish_ecrm.pt`，沿用其原有检测结构。运行时会显示实际加载的结构。复跑旧版跟踪时，指定 `--association-mode legacy`。

结果默认保存在本地资源目录的 `runs/<输入名>/`，也可通过 `--output` 指定输出根目录。`detections.csv` 记录逐帧检测框和置信度，`tracks.txt` 以 MOT 十列格式保存已确认的轨迹。序列的标注视频保存为 `annotated.mp4`，单张图片的标注结果保存为 `annotated.jpg`。

### 过线计数与评估

针对待评估的机位指定计数线和轨迹位移阈值。以下示例使用画面中央的竖直线段，最小位移取图像对角线的 2%。论文未给出端点和阈值的具体数值，这里仅作命令演示。

```shell
python run.py --source clip.mp4 --background reference.png --count-line 0.5 0 0.5 1 --min-displacement 0.02
python counting.py held_out_sequences.csv
```

每段视频的 `crossings.csv` 保存每次双向过线对应的帧号和轨迹 ID。计数器检查连续帧中实际观测到的中心，保留最终得到确认的轨迹，要求中心相对首次观测的最大位移达到指定阈值。仅接触线段后原路返回时不计数。

每种方法使用一份含 `sequence,gt_count,crossings_file` 三列的 CSV，每个测试序列占一行，包括零过线序列。分别填入序列名、人工标注的过线总数和对应运行的事件文件路径，路径可为绝对路径或相对于该 CSV 的路径。评估命令输出序列数、标注与预测总数，并按逐序列误差计算 MAE 和 RMSE。

### 训练与验证

在本地准备 YOLO 数据集描述文件。使用公开样例时，将数据集根目录指向 `dataset_sample/`，训练和验证路径分别设为 `images/train` 和 `images/val`，类别 `0` 的名称设为 `fish`。使用 `--paper` 训练论文结构，可用历史 FlowFish P2 权重初始化形状兼容的层。可学习的 DFEM 和六图 MECCM 需要训练。请将下例路径换成本地文件。数据跨多个机位时，训练和验证的 `--background` 可使用本地 CSV，列名为 `image,reference`，逐帧指定对应的无鱼参考图，相对路径以 CSV 所在目录为基准。

```powershell
python -m sonar_detection.train --paper --background "D:\local-data\references.csv" --data "D:\local-data\fish.yaml" --hyp "D:\local-data\hyp.yaml" --weights "D:\local-models\fish_ecrm.pt"
python -m sonar_detection.val --background "D:\local-data\references.csv" --data "D:\local-data\fish.yaml" --weights "D:\local-models\best.pt"
```

### 许可证与来源

第三方代码的许可条款和上游署名见对应模块的文件。[检测模块许可证](sonar_detection/LICENSE) · [检测模块来源](sonar_detection/NOTICE) · [跟踪模块许可证](sonar_tracking/LICENSE) · [跟踪模块来源](sonar_tracking/NOTICE)
