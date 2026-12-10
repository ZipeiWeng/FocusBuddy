# Pose 定位与可靠性实验（Phase 2）

仅比较 Full／Heavy + **同一人物裁剪 + 同一可靠性规则**的严格双方案实验，见 [独立启动、报告和截图说明](pose_pair_benchmark.md)。原四格工具保留。

本次保持 Full 为正常采集默认模型，增加可选 Heavy、动态人物裁剪和逐关键点可靠性检查。没有加入 Dynamic Hand ROI、手指模型、任务判断或新的平滑器。可靠性检查只能拒绝部分可疑估计，不能证明剩余坐标准确。

## Priority 0 检查结果

- Pose 直接接收当前摄像头帧的 BGR→RGB 副本；没有额外镜像、旋转或按屏幕位置交换左右。
- `11/13/15` 始终是人物自身的左肩／肘／腕，`12/14/16` 是右侧；画面左右不决定标签。
- 原先绘制采用 `round(x*(width-1))`，现统一为 `round(x*width)` 后对图像边缘做显示夹取。误差至多约1像素，不能解释截图里的大幅肘腕偏移。分析与人工误差计算使用连续 `x*width, y*height`，不把越界点夹回图内参与评价。[官方坐标定义](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)。
- 骨架先画在原始尺寸图上，再连同画面保持比例缩放。YOLO 可视化尺寸异常时回退原图与原始框，避免对错误尺寸叠加关键点。
- 同一采样的原图、Pose、YOLO、冻结显示和截图按同一个包关联；`SKIPPED` 不复用上一帧关键点。正常日志增加源帧 ID、源像素 SHA-256、会话及实际输入变换配置。
- 修复了可选 split 导出的信息缺失：新 Pose 原始输入坐标和可靠性字段也写入已有总表的 `pose_landmarks_json`，不改旧表头。
- 测试覆盖非方形图像、ROI 回映、实际输入像素、原图 hash、解剖左右、失败状态和保存／冻结的同帧关联。没有发现旧帧叠新画面的实际错误。

## 输入与模型实验

正常 Full-frame 继续使用 Tasks `VIDEO`，保持单摄像头循环和原有降频。Person Crop 为显式实验：只用**当前帧唯一、置信度至少0.5**的 YOLO person 框，每边默认扩大该框宽／高的35%。不复用旧框，不在项目中拉伸或镜像输入；不设置固定桌面坐标。

无人物、多人、低分、无效／过小框、YOLO 跳过／失败时回退完整帧，并记录原因。留白被图像边缘截断及关键点距裁剪边缘不足2像素会记录警告；留白无法保证模型漏框之外的手一定在内。

原始 ROI 模型输出保留为 `model_x/y/z`；源图归一化位置为：

```text
x = (roi_left + model_x * roi_width) / source_width
y = (roi_top  + model_y * roi_height) / source_height
```

`z` 保留原始模型输入尺度；`image_z` 只是按 ROI 宽度比例换算的派生值，不是测得深度。世界坐标保持原样。重复回映会报错。

动态裁剪会改变输入坐标系，因此 Crop 使用无跨帧状态的 Tasks `IMAGE`，避免原有 VIDEO 内部跟踪历史混入 ROI 变化。独立四格 Benchmark 的所有模型分支统一使用 IMAGE；这也意味着其耗时不能直接当作正常 VIDEO 模式的耗时。Full+Reliability 复用 Full 结果，只增加检查耗时。

## 逐点可靠性

原始坐标、visibility、presence、`score_qualified` 均保留；派生 `reliable`、`reliability_status/reasons` 与 `analysis_x/y` 单独保存。不可用的分析坐标为空，原始模型坐标仍可供审查。

| 逐点状态 | 定义 |
| --- | --- |
| `RELIABLE` | 通过当前启发式检查，仍可能持续性误定位 |
| `LOW_CONFIDENCE` | presence 低于配置阈值 |
| `OCCLUDED` | visibility 较低，是模型的遮挡提示而非人工确认 |
| `NOT_DETECTED` | 坐标缺失或姿态未检出 |
| `UNKNOWN` | 越界、无效数据、支撑不足、裁剪边缘、几何／时序／左右歧义等 |

默认 visibility／presence 门限均为0.5。检查同侧肩肘腕支撑、像素几何和身体尺度下的速度／骨长突变；头部速度门限为每秒4个身体尺度，其他点8个，另加0.15尺度位置容差。投影骨长变化需同时超过2.5倍及0.6尺度才标疑似异常。身体尺度来自可用肩宽／躯干长度并设图像尺度下限，不假设固定机位或人的真实臂长。

最多0.5秒的相邻间隔进行时序异常比较，长间隔、尺寸变化、丢失、重连及镜头移动提示会清基线。疑似左右身份交换会锁定相应关节对为 UNKNOWN，静止一帧不会解除；需姿态丢失／重置等重新建立基线。不交换 ID、不把旧坐标继续输出。短暂重叠也会标疑似歧义。多人时不冒认当前 Pose 对应的人。

预览实心点表示可用估计，红色空心圈与问号表示不可用估计；只连接可用端点。Motion 不使用不可靠腕点。可靠性处理异常时保留成功的模型原始结果，将分析状态设 UNKNOWN。

检查不修改坐标，因此不会直接把错点移到正确关节，也不会通过平滑降低表面误差。持续性高分误定位、前后臂重叠和左右身份重建仍可能出错。Priority 2 平滑与可选 Hand Landmarker 暂缓，先用人工真值判断问题；当前未加入额外平滑延迟。

## 运行

从项目根目录运行，依赖沿用 `requirements.txt`，没有新增 Python 依赖。首次准备相应官方资产：

```powershell
py -3.12 "data_collection/Camera/prepare_pose_model.py"
py -3.12 "data_collection/Camera/prepare_pose_model.py" --variant heavy

# 正常默认 Full + 逐点可靠性；每天仍一份完整 CSV
py -3.12 "data_collection/Camera/live_yolo.py" --imgsz 320 --pose-fps 5

# 可选动态人物裁剪（IMAGE 推理），不会默认替换 Full-frame
py -3.12 "data_collection/Camera/live_yolo.py" --imgsz 320 --pose-input person_crop --pose-crop-padding 0.35

# 可选 Heavy 单模型采集，Full 默认保持不变
py -3.12 "data_collection/Camera/live_yolo.py" --imgsz 320 --pose-model "data_collection/Camera/models/pose_landmarker_heavy.task"

# 四格同帧实验：Full 原始／Heavy／Full 人物裁剪／Full 可靠性
# 默认 ephemeral，不保存 CSV 或画面
py -3.12 "data_collection/Camera/pose_accuracy_benchmark.py" live --heavy

# 有界技术检查，不弹窗口
py -3.12 "data_collection/Camera/pose_accuracy_benchmark.py" live --heavy --max-frames 8 --max-seconds 15 --no-preview

# 原三 YOLO 对照保持独立，不加载 Pose
py -3.12 "data_collection/Camera/live_yolo.py" --mode benchmark
```

四格预览 Space 冻结／恢复（后台继续采样），Q／Esc／关闭窗口退出。关闭可靠性对照可用正常入口的 `--no-pose-reliability`，仍保留原有基本分数／手臂支撑检查。

## 少量自选原始帧与人工评价

明确选择 development 并允许截图后，按 S 保存当前显示帧的**原始 PNG 与预测 JSON**；冻结后保存仍关联冻结的同一帧。默认不会自动保存画面或连续视频。

```powershell
py -3.12 "data_collection/Camera/pose_accuracy_benchmark.py" live --heavy --recording-mode development --allow-snapshots

# 将下面文件名替换为实际按 S 保存的 JSON
py -3.12 "data_collection/Camera/pose_accuracy_benchmark.py" annotate "data/Camera/cameraActivityDataCollection/pose_accuracy/selected_frames/pose_实际编号.json"

py -3.12 "data_collection/Camera/pose_accuracy_benchmark.py" evaluate "data/Camera/cameraActivityDataCollection/pose_accuracy/pose_accuracy_frames_YYYY-MM-DD.csv" --ground-truth "data/Camera/cameraActivityDataCollection/pose_accuracy/pose_ground_truth_v1.csv"
```

标注不显示骨架以减少偏见。按提示点选人物自身的左右肩、肘、腕；O=遮挡、F=画外、U=不确定、B=返回、Q=放弃。再次标注同一帧会追加 revision，评价使用最新修订，历史保留。原始 PNG 的 SHA-256 和尺寸必须匹配；之前经过 AI 去提示条／拉正的展示图片不能作为实验真值。

评价分别报告 raw／reliable 两套结果：可见点欧氏像素误差的均值、中位数、P95、接受覆盖率，以及不可见点仍被输出／接受的比例。不确定 GT 不计误差；未检出／失败／计划运行但缺失的结果保留在覆盖率分母。未计划运行 Heavy 的会话不会算作 Heavy 漏检。汇总 `inference_failures` 是标注关节观测失败数，而非唯一失败帧数。

必须同时看误差与覆盖率；把困难点全拒绝能降低接受点误差，却不代表更准确。人体模型对遮挡点给出坐标本身是一个假设，可靠层是否仍把它当可见可用才是另一个指标。没有 GT 不输出准确率。

建议7类场景每类选2–3帧：桌面放手、单手举手机、双手持物、遮挡、交叉、转头、改变机位。不要只选择模型表现好的帧；对照用同一帧、相同门限、原始结果和相同标注。

## 文件与隐私

- 正常采集沿用 `data/Camera/cameraActivityDataCollection/camera_observations_v3_YYYY-MM-DD.csv`，完整 Pose JSON 包括原始／映射坐标、状态、配置、模型名／资产 hash／SDK 版本和耗时；没有新增 CSV 列或覆盖旧数据。
- 显式 development 对照：`pose_accuracy/pose_accuracy_frames_YYYY-MM-DD.csv`，每帧一行保存全部方案及配置、源帧 ID、时间和实际 FPS。
- 人工标注：`pose_accuracy/pose_ground_truth_v1.csv`；结果：`pose_accuracy/pose_accuracy_metrics_YYYY-MM-DD.csv`。
- 显式 S 选帧：`pose_accuracy/selected_frames/`；本次应用户请求保存的两张真实对照图在 `pose_accuracy/screenshots/`。
- 默认目录受 `.gitignore` 的 `data/` 保护。ephemeral 不创建数据目录；模型资产另在忽略的 models/。没有视频录制，也没有 Activity Recognition。
- 不保存画面会限制完整重跑视觉模型；只有明确选择的少量原始测试帧可完整复查。正常日志仍不默认包含图像。

## 本轮实际验证（2026-12-07）

最终248项 Camera 相关合成／模拟回归测试通过，包含原 YOLO 三模型 Benchmark、坐标／同帧关联、ROI、逐点可靠性、身份歧义保持、CSV兼容、GT修订、分母与不可见点评价、无图像默认行为。它们不代表人体定位准确率。

真实 ESP32 320×240 流、YOLO26m／imgsz320、所有对照 Pose 为 CPU IMAGE，约60.27秒处理210帧；整体推理处理约3.63 FPS（并行取最新帧，三个 Pose 模型依次处理同一帧）。

| 方案 | 模型推理平均时间 | 返回姿态／未返回 |
| --- | ---: | ---: |
| Full 原始 | 39.20 ms | 208／2 |
| Heavy 原始 | 86.03 ms | 208／2 |
| Full 人物裁剪 | 36.30 ms | 202／8 |
| Full 可靠性 | 额外0.68 ms，复用 Full 推理 | 同 Full |

裁剪实际运行190帧，其余20帧因 YOLO 返回多个 person 回退 Full-frame。计数是模型状态而非准确率；裁剪未检出更多，不支持默认启用。用户没有注意完整动作对照，不能声称七类场景定位准确度通过验收；也没有人工 GT，不能声称 Heavy 更准确，因此保留默认 Full。

随后最终技术短测：四格8帧全部返回，Full／Heavy／Crop约37.97／83.65／36.93 ms，可靠性额外0.66 ms；正常 VIDEO Single 与 Crop Single 各8条采样正常退出。这些是运行和记录流程验证。上述测试为 ephemeral；之后用户明确要求，才额外保存两张同帧实际关键点图，未使用 AI 重绘。

历史 `camera_motion_2026-12-07.csv` 与 `camera_observations_v3_2026-12-07.csv` 的 SHA-256 分别保持 `BFD2FE9C36A5D200727C81D8C42EB48AC2C673A08004B6EAC3D801D0BADAEBD7`、`CCD46D671D3C20EB805664CE4A3D43DD36D90A1FC59BA622155B4A50488D5052`。

回归测试命令（使用合成帧／模拟模型，不代表人体定位准确率）：

```powershell
py -3.12 -B -W error -m unittest discover -s tests -p "test_pose*.py"
py -3.12 -B -W error -m unittest discover -s tests -p "test_camera*.py"
py -3.12 -B -W error -m unittest discover -s tests -p "test_single_camera_observation.py"
py -3.12 -B -W error -m unittest discover -s tests -p "test_motion_features.py"
py -3.12 -B -W error -m unittest discover -s tests -p "test_yolo*.py"
py -3.12 -B -W error -m unittest discover -s tests -p "test_live_camera.py"
```

## 代码改动范围

新增 `data_collection/Camera/pose_input.py`、`pose_reliability.py`、`pose_accuracy_benchmark.py`；修改同目录的 `pose_observation.py`、`single_camera_observation.py`、`live_yolo.py`、`camera_observation_logging.py`、`prepare_pose_model.py`，以及项目 `.gitignore`。新增3份对应模块测试，补充 `test_pose_observation.py`、`test_camera_phase2_live.py`、`test_single_camera_observation.py`、`test_camera_observation_logging.py`。文档为本文与 `camera_phase2.md` 的链接更新。未修改 PC／Browser／Phone／Robot 或 YOLO 权重，未 commit／push。
