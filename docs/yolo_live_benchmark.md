# Phase 1：实时 YOLO 单模型与三模型基线

入口是 `data_collection/Camera/live_yolo.py`。Benchmark 保持本页描述的原始 YOLO 受控实验，不运行 Pose、Motion 特征或活动判断。Single 当前默认启用 [Phase 2 基础视觉观测](camera_phase2.md)，仍使用 YOLO26m 和 development，并将完整 YOLO／Pose／Motion 保存在原 Camera 数据文件夹内的一份每日 CSV；加 `--no-visual-features` 可复现本页的 Phase 1 纯 YOLO Single。原 `camera_motion_logger.py` 和历史 CSV 保留。

## 启动

在项目根目录运行：

```powershell
# 正常 Single：完整 YOLO／Pose／Motion，默认单文件布局
py "data_collection/Camera/live_yolo.py"

# Phase 1 纯 YOLO Single，YOLO26m
py "data_collection/Camera/live_yolo.py" --no-visual-features

# Single：指定其他模型，采集30帧后保留预览
py "data_collection/Camera/live_yolo.py" --no-visual-features --model yolo26s.pt --max-frames 30

# Benchmark：单一窗口从左到右 YOLO26n / YOLO26s / YOLO26m
py "data_collection/Camera/live_yolo.py" --mode benchmark

# 开启默认balanced自动截图：同类区域30秒冷却、全局间隔15秒、每次最多100次
py "data_collection/Camera/live_yolo.py" --mode benchmark --auto-screenshots --auto-capture-policy balanced --disagreement-min-conf 0.5 --screenshot-cooldown 30 --screenshot-min-interval 15 --max-auto-screenshots 100

# 可选：strict要求三个模型结果各不相同，筛选更严格
py "data_collection/Camera/live_yolo.py" --mode benchmark --auto-screenshots --auto-capture-policy strict --disagreement-min-conf 0.6

# 可选：恢复较宽的旧触发范围；置信度差触发仅可在broad策略中开启
py "data_collection/Camera/live_yolo.py" --mode benchmark --auto-screenshots --auto-capture-policy broad --confidence-gap 0.4

# 一次有限的无界面实验
py "data_collection/Camera/live_yolo.py" --mode benchmark --no-preview --max-frames 30

# 顺序读取：用于回放或排查，不启用最新帧槽
py "data_collection/Camera/live_yolo.py" --mode benchmark --capture-mode sequential

# CPU 加速实验：三个模型统一使用320；与默认640分开比较
py "data_collection/Camera/live_yolo.py" --mode benchmark --device cpu --imgsz 320
```

摄像头默认是当前项目使用的 `http://192.168.1.190:81/stream`，可用 `--camera-url` 指定。`--output-dir` 可更换输出根目录。模型路径可用 Single 的 `--model`，或 Benchmark 的 `--n-model`、`--s-model`、`--m-model` 指定。缺少权重时 Ultralytics 可能下载模型；本功能没有云端图像分析或上传步骤。

`--device cpu` 使用 CPU；已配置可用 CUDA 环境时可用 `--device 0`。硬件支持与实际速度需要实机验证，不以模拟测试代表。

默认 `--capture-mode latest`：单一后台 reader 持续读摄像头，只保留容量为1的最新帧槽。`--max-frames` 统计被选中处理的帧和断流记录次数，不包含预热；reader 实际读取的源帧总数可能更多。

## 预览与截图

先点击预览窗口，再使用：

| 按键 | 行为 |
| --- | --- |
| Space | 冻结／恢复显示，采集仍继续 |
| S | 显式手动保存当前显示帧的对照图和无框原图 |
| A | Benchmark 自动分歧截图开关 |
| Q / Esc / 关闭窗口 | 退出并释放摄像头 |

Benchmark 只有一个大窗口，三列固定顺序为 n、s、m。每列显示对应模型的全部原始检测框、原始类别和置信度，以及模型名、Frame ID、推理耗时；公共区域显示处理 FPS、摄像头状态、帧龄、自动截图开关、当前 balanced／strict／broad 策略及保存状态。帧龄表示 PC 收到该帧至当前显示的时间，**不是摄像头曝光到屏幕的硬件端到端延迟**；冻结显示时它也会继续增加。

冻结显示后按 S，保存的是**当前显示的那一帧**，其 `session_id`、`frame_id` 与原始数据一致，不会把后台已经推进的另一帧误配给截图。`--close-preview-on-finish` 可让有限实验自动关闭预览。

自动截图默认关闭，S 是用户显式保存操作。开启自动截图后，默认 `--auto-capture-policy balanced`。n／s／m 必须全部推理成功；同位置匹配使用 IoU 至少 `max(--match-iou, 0.4)`，有效检测框的默认置信度门限为 `--disagreement-min-conf 0.5`。满足以下任一种情况即可成为截图候选：

- 至少两个相互对应的高置信度框给出不同类别。允许“手机／手机／瓶子”这类2对1分歧，不要求三种结果各不相同。
- 两个模型都在同一位置返回达到置信度门限的手机框，另一个模型既没有匹配框，也没有附近候选框。
- 只有一个模型返回手机框，但其置信度至少为 `max(--disagreement-min-conf, 0.7)`，且另外两个模型各自既没有该位置的匹配框，也没有附近候选框。

附近有低置信度框，或同类手机框互相包含、仅因尺寸不同导致 IoU 不足时，按对应关系不确定处理，不把它当成“没有检测到”。小幅置信度差、框的轻微位置变化和尺寸差本身不会触发 balanced 截图，默认不按分数差截图。任一模型推理失败也不触发。

`--auto-capture-policy strict` 仍可显式选择：要求三个对应框给出三种不同类别，或两个不同类别加第三个模型明确缺失，匹配 IoU 至少为 `max(--match-iou, 0.5)`；严格示例另将置信度门限设为0.6。要求三个结果各不相同会漏掉“手机／手机／瓶子”等有意义的分歧，因此默认采用 balanced。

显式指定 `--auto-capture-policy broad` 可恢复较宽的旧触发范围，包括部分模型检测到手机、空间对应的类别冲突等。`--confidence-gap` 仅允许与 broad 一起使用，用于额外触发对应物体的置信度分歧；balanced 和 strict 不接受该参数。空间不对应的物体不会被当成同一物体的类别冲突。这些策略仅控制图片选择，模型原始 CSV 仍完整保存全部实际返回的类别、框和置信度，不受截图门限筛除。

同类型、相近区域的分歧默认使用 `--screenshot-cooldown 30`，即30秒冷却；`--screenshot-min-interval 15` 另要求全局相邻两次成功自动截图至少间隔15秒。`--max-auto-screenshots` 控制每个 session 的自动保存上限，默认100次，设为 `0` 时禁止自动保存。手动 S 不受区域冷却、全局间隔或自动限额限制。一次保存包含三联对照图、同一帧无框原图及关联记录。空间匹配本身是分析启发式，不修改模型原始标签，也不证明哪一模型正确。

界面区分 `No qualifying disagreement`（没有符合门限的分歧）、`Candidate found; cooldown`（有候选但仍在冷却或全局间隔内）和 `limit reached`（达到自动截图上限），便于判断未截图的原因。

自动截图状态、策略和实际门限写入 `frame_config_json`：`automatic_capture_enabled` 是布尔开关；其余包括 `automatic_capture_policy`、`disagreement_min_confidence`、`disagreement_match_iou`、`screenshot_min_interval_seconds` 和 `screenshot_region_cooldown_seconds`，便于区分不同实验的截图筛选条件。

截图文件使用较短的 `capture_{uuid}_comparison.png` 和 `capture_{uuid}_original.png`。此前长文件名与 OneDrive 项目路径拼接后曾达到272字符，触发 `FileNotFoundError`；缩短文件名后，完整 session／frame 关联仍保留在 CSV 中。保存失败时，终端和界面显示具体错误原因；自动保存按区域冷却配置、至少等待1秒后才重试，当前默认等待30秒，避免每帧重复报错。失败不计入成功截图限额。

## 同帧公平性与性能

- 只有一个 reader 读取摄像头连接；断流由该 reader 重连，不让三个模型分别读流。latest 模式在每轮推理开始时从容量为1的槽中选定一帧，将它锁定为本轮所有模型的共同输入；推理期间 reader 继续更新下一轮可选的最新帧。旧帧由所有模型共同跳过，不会出现各模型比较不同时间画面的情况。
- 所有模型收到选定帧的独立副本；副本像素相同，避免一个模型原地修改输入影响其他模型。`--capture-mode sequential` 保留逐次读取方式，适合回放和排查；它不使用最新帧覆盖策略。
- 三模型共享 `--conf 0.25`、`--iou 0.5`、`--imgsz 640`、`--max-det 1000` 等配置，关闭增强、半精度及按类别筛选；不允许每个模型单独读帧或独立跳帧。
- FP32 配置按安装的 Ultralytics 版本兼容：新接口使用 `quantize=None`，旧接口使用 `half=False`，避免新版本在每帧输出弃用警告；三个模型使用同一套配置。
- 默认 `--warmup 1`，预热不写入实验原始数据；`--warmup 0` 可禁用。CUDA 计时会同步设备，避免把异步调度时间当作推理完成时间。
- 模型耗时和整体处理 FPS 分开记录。三模型顺序运行不等于三倍摄像头采样率；网络和推理较慢时整体 FPS 会下降。
- 模型异常、摄像头断流与正常零检测区分：正常零检测是 `[]`，未知／失败输出不伪装成空检测。某模型失败不会用另一模型的结果或上一帧结果替代它。

YOLO Raw 指模型／框架完成标准后处理后返回、尚未经过 FocusBuddy 自定义筛选的结构化检测，不是未经阈值处理的神经网络张量。YOLO26 的实际后处理可能是 NMS 或端到端路径，应根据运行时记录解释 IoU 参数，不应声称 NMS-free 路径也执行了 IoU NMS。

此前 CPU 最近100帧的记录中，n／s／m 的推理耗时约为46.5／94.8／254.7毫秒，三模型顺序计算本身就约需0.4秒，加上其他开销后整体约2.4 FPS。最新帧槽用于减少积压，不能消除模型计算时间。`--imgsz 320` 可同时降低三个模型的输入尺寸以尝试加速，但会改变检测条件，不能与默认640的结果混作同一配置；默认仍是640。新读取方案尚未经过真实摄像头长时间验证，不能据此声称已消除长期延迟。

## 文件和隐私

Phase 1 Single（`--no-visual-features`）原始记录保存在 `data/Camera/cameraActivityDataCollection/camera_yolo_samples_YYYY-MM-DD.csv`。正常 Phase 2 Single 默认 `--camera-csv-layout single`，直接沿用原文件夹，写入一份 `data/Camera/cameraActivityDataCollection/camera_observations_v3_YYYY-MM-DD.csv`：每次采样一行，`yolo_detections_json` 和 `pose_landmarks_json` 是完整数组，Motion、时间、模型配置和错误保存在同一行的其他列中。`--camera-csv-layout split` 仅供 development 显式导出旧关联三表，详见 Phase 2 文档。旧 `camera_motion_YYYY-MM-DD.csv` 缺少完整原始 Pose 等字段，原地保留，不改表头、不覆盖。Single 手动截图存入同一输出目录下的 `screenshots/`，关联记录为 `yolo_disagreements_YYYY-MM-DD.csv`。本次单文件调整不改变 Benchmark 文件；Benchmark 仍使用 Camera 数据目录内独立的 `benchmarks/` 子目录，结构为：

```text
data/Camera/cameraActivityDataCollection/benchmarks/
    yolo_comparison_YYYY-MM-DD.csv
    yolo_benchmark_detections_YYYY-MM-DD.csv
    screenshots/
    yolo_disagreements_YYYY-MM-DD.csv
    yolo_ground_truth.csv
    yolo_benchmark_analysis_YYYY-MM-DD.csv
```

旧 `analysis/benchmarks/` 目录中的历史实验文件保留，不自动移动、删除或覆盖。需要继续写入该历史目录时，可显式指定 `--output-dir analysis/benchmarks`。

文件按 UTC 日期追加，schema 不兼容时拒绝追加，不覆盖历史。每次运行分配新的 `session_id`，每帧使用 `frame_id`，CSV、截图和分歧记录共用这两个标识。成功帧的 `timestamp_utc` 是 PC 读到该帧的时间，不是摄像头硬件曝光时间；断流记录使用该次采集尝试的时间。

横向 CSV 每行对应同一帧，包含 `n/s/m_model_name`、`n/s/m_raw_detections` JSON、`n/s/m_inference_ms` 与 `n/s/m_inference_status`，并记录公共阈值、尺寸、摄像头状态和 FPS。Long CSV 每行一个框，保留模型、类别 ID／名称、置信度、像素坐标与对应 session／frame；不会把 `bottle` 改成 `cell phone`。

每模型的配置放在其 `n/s/m_config_json`，同时保留请求的阈值／尺寸及 `effective_*` 的实际阈值、尺寸和设备，以及 `postprocess_mode`；公共请求配置和采集元数据放在 `frame_config_json`。例如端到端路径会明确标记为 `ultralytics_end2end`，不能仅根据传入的 IoU 值认定执行了 NMS。分歧记录在 `yolo_disagreements_*`：包含原始检测相关的模型和框、类型、触发理由与两张图片的路径；手动截图标记为 `MANUAL`，不冒充模型分歧。

`frame_config_json` 中的采集追踪字段：

| 字段 | 含义 |
| --- | --- |
| `capture_policy` | latest 或 sequential 读取策略 |
| `camera_frame_sequence` | reader 的源帧序号，与本轮 `frame_id` 区分 |
| `skipped_camera_frames` | 两轮选中帧之间共同跳过的源帧数 |
| `camera_failures_total` | 累计采集失败次数 |
| `last_capture_error`、`last_capture_error_at` | 最近一次采集错误及其 UTC 时间 |
| `capture_age_at_inference_ms` | PC 收帧至开始本轮推理的帧龄 |
| `capture_age_at_write_ms` | PC 收帧至写入本轮记录的帧龄 |

`--recording-mode development` 默认保存完整原始数据。正常 Phase 2 Single 的 development 默认 single 布局，minimal 也在同一份观测表内嵌完整 YOLO／Pose JSON；只有 development 显式选择 split 时才导出三表。Benchmark 的 minimal 继续只保留完整 wide CSV，省略重复的 long 明细；Phase 1 Single 的 minimal 保留其完整原始检测单 CSV。ephemeral 仅内存分析，不保存行为 CSV、截图或原图，S／自动截图均不能绕过该限制。所有模式均不录制连续视频。旧 Camera Logger 的 minimal 规则仍按原活动采集文档执行。

默认的 Single 与 Benchmark 数据都在已被 `.gitignore` 忽略的 `data/` 中。旧 `analysis/benchmarks/`、复制到其他位置的新 Single／Benchmark CSV，以及使用自定义 `--output-dir` 保存的新 `capture_*_comparison.png`／`capture_*_original.png` 截图对，也有对应忽略规则；旧命名截图的保护规则继续保留。截图可能含人物、屏幕和私人场景，仅本地保留。不要将真实实验截图或 CSV 复制进公开文档目录；分享示例应使用明确标注的合成数据。

## 简单人工 Ground Truth

支持对某个 session 的帧范围或 UTC 时间范围标注“手机可见／不可见／未知”：

```powershell
py "data_collection/Camera/yolo_ground_truth.py" annotate --directory "data/Camera/cameraActivityDataCollection/benchmarks" --session-id SESSION --phone-present yes --start-frame 10 --end-frame 30

py "data_collection/Camera/yolo_ground_truth.py" annotate --directory "data/Camera/cameraActivityDataCollection/benchmarks" --session-id SESSION --phone-present no --start-time "2026-12-07T12:00:00Z" --end-time "2026-12-07T12:00:10Z"
```

命令返回 `annotation_id`。要修正标签或范围，重新提供完整参数，并加 `--annotation-id 原ID`；系统追加新 revision，不覆盖旧标注历史。请按原始画面或受控人工观察标注，不能拿某一个模型的结果直接充当真值。

分析命令：

```powershell
py "data_collection/Camera/yolo_ground_truth.py" analyze --comparison "data/Camera/cameraActivityDataCollection/benchmarks/yolo_comparison_2026-12-07.csv" --directory "data/Camera/cameraActivityDataCollection/benchmarks"
```

该分析针对**帧级手机可见性**计算 TP／FP／FN、Precision／Recall，不是 bbox IoU 标注评估或 mAP。没有 Ground Truth 时只报告模型间差异，不能断言模型准确率；未标注、未知、冲突的 Ground Truth 或推理失败的模型输出应与有效样本分开统计。

## 验证边界

运行本阶段全部测试及原有 Camera 回归测试（不连接摄像头、不加载权重）：

```powershell
py -3.12 -B -W error -m unittest discover -s tests -p "test_yolo*.py" -v
py -3.12 -B -W error -m unittest discover -s tests -p "test_live_camera.py" -v
py -3.12 -B -W error -m unittest discover -s tests -p "test_camera*.py" -v
```

本次已实际通过：

- 本轮 balanced 截图策略更新后的89项 YOLO 测试、8项 reader 测试及原有 Camera 的28项回归测试全部通过，共125项；历史 Camera CSV 不作迁移或修改。
- 离线检查最近300帧模型输出：未计冷却前，strict（置信门限0.6）为0个候选帧，balanced（0.5）为3个，broad 为138个。此检查未保存新截图，只验证筛选频率差异，不代表模型检测准确率。
- 集成测试使用合成帧、模拟模型和临时目录，验证同帧、收帧时间戳、请求／实际配置、新旧 SDK 的 FP32 兼容、原始标签、错误状态、预览控制、文件关联及隐私开关；其中还使用真实 OpenCV 在内存渲染三栏、完整框及标签。reader 测试以模拟输入验证最新帧槽、共同跳帧和失败追踪，不代表真实摄像头长时间测试。
- 本地 `yolo26n.pt`、`yolo26s.pt`、`yolo26m.pt` 的合成黑帧 smoke test：Ultralytics 8.4.229、CPU、`imgsz=320`、每模型预热1次，三模型均返回 `OK`，三栏图可编码为 PNG，临时 CSV 可回读。这不是检测准确率测试。
- 实际 ESP32-S3 单次实时采集：同一张 320×240 帧交给三个模型，CPU、`imgsz=640`、ephemeral／no-preview，三模型均返回 `OK`；未持久化画面或行为记录。
- 实际 ESP32-S3 与 OpenCV 三栏 GUI 短测：`--mode benchmark --recording-mode ephemeral --device cpu --max-frames 3 --close-preview-on-finish --camera-timeout 3`，三联窗口运行并正常退出，未持久化画面或行为记录。此检查未人工核对真实分歧匹配的准确性。
- 新 latest 方案的本机 HTTP 合成 MJPEG 流测试：使用真实 OpenCV、真实本地 n／s／m 权重、CPU、`imgsz=320`、ephemeral、4个选中帧。源帧序号为48／52／55／60，三个模型共同跳过47／3／2／4个源帧，推理开始时的 PC 收帧年龄约47／32／62／0毫秒，三模型均返回 `OK`，无持久化 CSV 或画面。这是合成视频流集成验证，不是真实 ESP32 的新方案延迟或场景准确性测试。
- 在实际 OneDrive Camera 输出目录的隔离临时子目录中，使用真实 OpenCV 保存并读回纯合成对照图与原图，完整路径249字符，验证短文件名可用；测试目录随后清理，没有触及已有实验数据。

上述 ESP32 短测发生在最新帧读取方案调整前。当前尚未验证新方案的真实摄像头长时间延迟与网络稳定性、GPU 计时与性能、真实场景分歧截图的识别质量及基于人工 Ground Truth 的检测准确率。短测不代表这些长期或准确性结论。
