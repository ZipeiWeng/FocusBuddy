# Phase 2：YOLO、Pose 与基础运动观测

当前正常采集已进入 [Phase 3](camera_phase3.md)：暂定 Heavy、安全人物裁剪、可靠手腕 Hand ROI 和单份 v4 CSV。下文保留 Phase 2 的实现与测试记录；Full 及旧 v3 路径仍可显式配置使用，历史数据不迁移。

最新的坐标审计、可选 Heavy／人物裁剪、逐点可靠性与人工像素评价见 [Pose 定位与可靠性实验](pose_accuracy_reliability.md)。以下验证数字包含早期版本的历史记录；最新对照结果以该文档为准。

`live_yolo.py` 的 Single 模式现在默认使用 YOLO26m、MediaPipe Pose Landmarker Full 和 Motion Features。它们共享同一次摄像头读取及选中的原始帧，只记录视觉观测，不输出 `PHONE_USE`、`SCREEN_VIEWING`、`ON_TASK` 或任务相关性判断。YOLO 返回的类别、框及置信度原样保存，不修正 DJI 相机等物体的误识别。

## 安装与运行

在项目根目录、Windows / Python 3.12 环境执行：

```powershell
py -3.12 -m pip install -r "data_collection/Camera/requirements.txt"
py -3.12 "data_collection/Camera/prepare_pose_model.py"

# 可选 Lite 模型：降低 Pose 开销，保留人工对照选项
py -3.12 "data_collection/Camera/prepare_pose_model.py" --variant lite
py -3.12 "data_collection/Camera/live_yolo.py" --imgsz 320 --pose-model "data_collection/Camera/models/pose_landmarker_lite.task"

# 默认 Single：YOLO26m + Pose + Motion，development 完整记录到一份 CSV
py -3.12 "data_collection/Camera/live_yolo.py"

# CPU 较慢时：统一调整 YOLO 输入尺寸，并限制 Pose 频率
py -3.12 "data_collection/Camera/live_yolo.py" --imgsz 320 --pose-fps 2

# 选择其他现有 YOLO 模型
py -3.12 "data_collection/Camera/live_yolo.py" --model yolo26s.pt

# 恢复 Phase 1 Single 原始检测单 CSV
py -3.12 "data_collection/Camera/live_yolo.py" --no-visual-features

# 可选：development 显式导出旧的关联三表布局
py -3.12 "data_collection/Camera/live_yolo.py" --camera-csv-layout split

# Benchmark 保持独立，不加载 Pose，也不运行 Motion
py -3.12 "data_collection/Camera/live_yolo.py" --mode benchmark
```

本次依赖为 `mediapipe==1.3.0`、`ultralytics==8.4.229`、`opencv-contrib-python==5.1.0.95`、`numpy>=2.0,<3`，复用已有 YOLO 权重。摄像头默认仍为 `http://192.168.1.190:81/stream`，可用 `--camera-url` 修改。

模型准备脚本默认显式下载[官方 Pose Full v1 模型](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task)，保存到 `data_collection/Camera/models/pose_landmarker_full.task`，SHA-256 为 `5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1`。`--variant lite` 则准备 Lite v1，SHA-256 为 `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`。已有文件会先校验并保留，校验失败也不会覆盖。运行入口不会偷偷下载缺失模型：依赖或模型不可用时记录 `UNAVAILABLE`，YOLO 继续运行。

默认 `--yolo-fps 0`，即每个选中帧都运行 YOLO；`--pose-fps 5` 表示 Pose 最高每秒5次，设为0表示每个选中帧都运行。实际频率受 CPU、推理和网络限制，预览与配置 JSON 会记录实际频率。`--no-pose` 可停用 Pose 而继续记录 YOLO 与像素运动。Benchmark 不接受启用 Pose/Motion 或限制 YOLO 频率的选项，保持三模型同帧对照条件。

## 预览和采样状态

先点击预览窗口，再按 **P** 切换骨架、**Space** 冻结／恢复显示、**Q / Esc** 退出。冻结显示时后台仍采集。默认只画精选上半身点，左右臂分色并使用短标签；所有33点仍保存。骨架只画当前帧通过质量检查的点及两端均可用的连线，Pose 降频跳过的帧不叠加上一帧骨架。

公共区域显示摄像头状态、处理 FPS、PC 收帧至显示的帧龄；Single 额外显示 Pose 推理状态及耗时、YOLO/Pose 实际 Hz、手腕测量状态。`Pose inference: OK` 只表示模型成功返回，不能代表关键点定位准确；`Camera motion: STABLE` 指镜头运动估计稳定，不表示人物或手腕没有运动。帧龄不是摄像头曝光至屏幕的硬件端到端延迟。

| 状态 | 含义 |
| --- | --- |
| `OK` | 模型实际运行并返回可检查的结果；不保证每个关键点可靠 |
| `NO_POSE` | Pose 实际运行，但未返回人体姿态 |
| `SKIPPED` | 该帧因处理频率限制未运行对应模型，不等于未检出 |
| `ERROR` / `UNAVAILABLE` | 运行失败／依赖或模型不可用，不当作无人 |
| `NOT_RUN` / `DISABLED` | 摄像头断流等情况下未运行／用户停用 |

使用 Tasks API 的 `VIDEO` 模式，输入同一帧 BGR→RGB，传入由 PC 单调时钟派生的毫秒时间戳。重复或倒退的整数时间戳会递增到前值之后，封装同时记录请求值、实际值和调整标记。没有为 Pose 建立第二条摄像头连接。[官方 API 与坐标定义](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker?tab=Python)。

## CSV 与关联

直接沿用原来的 `data/Camera/cameraActivityDataCollection/` 文件夹，不新建普通采集目录。Development 默认 `--camera-csv-layout single`，每天只写一份完整观测 CSV：

```text
data/Camera/cameraActivityDataCollection/
    camera_observations_v3_YYYY-MM-DD.csv
```

文件按 UTC 日期追加，`schema_version=camera_observations_v3`，每个采样一行。每次运行一个 `session_id`，每次采样一个新 UUID `sample_id`；YOLO、Pose 和 Motion 都在同一行，共用 `timestamp_utc`、`frame_id`。时间是 PC 收到帧的时间，不是摄像头曝光时间。写入锁和表头检查沿用已有存储工具。

| 字段组 | 同一行保存的内容 |
| --- | --- |
| 基础元数据 | session／sample／frame ID、UTC 时间、摄像头状态、宽高、采样间隔及实际 FPS |
| `yolo_detections_json` | 完整检测数组：每个实际返回框的类别 ID／名称、置信度、原图像素 `bbox_xyxy` 等，不只保存 person／phone 筛选结果 |
| `pose_landmarks_json` | 完整关键点数组：pose 索引、landmark ID／名称、x/y/z、visibility/presence、reliable、missing_reason；有返回时附 world_x/y/z |
| 模型与 Motion 标量／配置列 | YOLO／Pose 模型名称、状态、耗时、配置 JSON、错误，以及 Motion 数值、有效性和实际时间间隔 |

正常零检测和 `NO_POSE` 的数组为 `[]`；未运行、跳过或失败的结果保持未知，并由相应状态说明，不复制上一帧结果。读取时解析两个 JSON 字段即可展开全部物体和关键点，无需同时读取三份文件。

旧 `camera_motion_YYYY-MM-DD.csv` 的表头和内容较早，不包含完整 YOLO 原始输出及全部 Pose 信息，所以不往里面硬加新字段。旧 CSV、之前生成的 v3 明细表均原地保留，不删除、不覆盖、不改表头；往后正常采集只向新的单文件追加。

如需兼容已有三表分析脚本，可在 development 显式传 `--camera-csv-layout split`，额外生成 `camera_detections_v3_YYYY-MM-DD.csv` 和 `camera_pose_v3_YYYY-MM-DD.csv`。三表通过 **session_id + sample_id** 关联；总表每次采样一行，明细只含实际返回项，应左连接总表判断未检出／未运行状态。历史 split 行的 JSON 字段可能为空，需要通过旧明细表读取；程序不自动迁移历史数据。这个布局选项只用于正常 Single 观测，Benchmark 的 wide／long 实验文件保持原样。

Pose 的 x/y 为按图像宽／高归一化的估计坐标，z 为模型的相对深度；可选 world_x/y/z 为模型世界坐标估计、单位米。33个 Pose 点包括头、肩、肘、腕及模型自带的粗粒度手脚点，没有另加精细手指模型。`score_qualified` 保留单点门限检查（默认 visibility／presence≥0.5，坐标有效且在图内）；`reliable` 另外经过同帧手臂支撑检查：腕还需同侧肩和肘可用，粗手点还需腕可用，否则加入 `arm_chain_incomplete` 原因，不绘制或计算相应腕速。策略版本写入 Pose 配置 `quality_policy_version=pose_quality_arm_chain_v1`。

以上标记是应用层可用性检查，**不等于定位准确率**。原始 x/y/z、visibility、presence 和全部点始终保留；缺失坐标为空，不补零、不插值、不按固定机位纠正坐标。此检查会减少可测帧，只能避免部分孤立估计被误用，不能让原本错误的模型位置变正确。完全侧面、低分辨率、遮挡和逆光仍需机位与人工对照验证。

Development 的默认 single 布局和 `--recording-mode minimal` 都只写上述单表，并保留完整 YOLO／Pose JSON；`split` 仅供 development 显式选择。每行有 `recording_mode` 区分。`ephemeral` 只保留内存状态，不写 CSV、图像或活动历史。所有模式默认不录视频／图片；**S** 是显式保存当前显示对照图及原图的操作，ephemeral 会拒绝保存。默认数据目录和模型缓存已受 `.gitignore` 保护。

## Motion 的方法和单位

| 特征 | 计算与单位 |
| --- | --- |
| `overall_motion_score` | 复用现有逻辑：相邻选中帧缩放为160×120灰度，逐像素绝对差均值／255，范围0–1；不是速度 |
| `person_motion_score` | 两次实际 YOLO 结果都只有一个 person，框 IoU≥0.3，取两框交集内相同图像像素比较灰度绝对差／255；不做物体追踪 |
| `left/right_wrist_movement` | 相邻有效 Pose 中同一手腕的 `sqrt(dx²+dy²)/dt`，单位为归一化图像坐标距离／秒 |
| `head_movement` | 对两次 Pose 都可靠的0–8号头部点，先平均 x/y 位移，再取向量长度／dt；至少一个共同可靠点 |
| `upper_body_movement` | 两侧肩膀11／12号点均共同可靠时，取肩膀中心位移长度／dt；不代表完整躯干或3D运动 |

`motion_dt_seconds`、`person_dt_seconds`、`pose_dt_seconds` 分别保留实际比较间隔。降频帧不复制旧框或坐标；下次真实推理时可与上一实际有效样本比较，dt 按两次采样真实间隔计算。

只有有效性为 `OK` 时，数值0才表示未观察到明显变化。`WARMUP`、`SKIPPED`、`OCCLUDED`、`NO_PERSON`、`AMBIGUOUS`、`GAP` 或失败时，不能将空值解释为没有运动。当前 YOLO 实际检测到多个人时，人物 ROI 和身体关键点速度都标 `AMBIGUOUS`，防止单 Pose 选择不同人而误算运动；原始输出仍保留。默认超过 `--motion-max-gap 2` 秒、非递增时间、画面尺寸变化或断流都会使相应基线失效；手腕遮挡后重新出现也需重新建立有效比较。

镜头移动使用排除人物框后的背景相位相关和对齐改善作启发式检查，不使用固定机位坐标。背景不足、低纹理或证据不足为 `UNDETERMINED`；怀疑镜头移动时标记 `CAMERA_MOTION_SUSPECTED` 并使人物／关键点运动测量失效。全画面差分仍只是像素变化。该启发式不能保证识别所有镜头移动；图像运动可能包含镜头、光照或遮挡影响，**不等于世界空间运动，更不表示用户是否专心。**

## 验证与限制

默认 Full、单文件布局和手臂支撑检查更新后，192项 Camera 相关回归测试通过，覆盖完整JSON、同日追加、旧CSV保护、未运行与空结果区分、孤立腕点不参与运动计算、原三表显式导出，以及Single／Benchmark兼容。这些合成／模拟测试验证程序行为，不测量真实定位准确率。

2026-12-07 增加了同一条 ESP32 流、同一帧的 Lite／Full 人工对照，只在内存分析，不保存画面或 CSV。最初约30秒的201帧对照中，两模型均正常返回，Lite 平均约9.92毫秒，Full 约13.55毫秒；这只是本机当次耗时。用户最初认为纯侧面机位下两者都不准确；调整到斜前方并确认窗口可见后，用户观察到 **Full 的腕点及肘腕连线更贴合**，因此正常采集默认改为 Full，Lite 仍可显式选择。没有人工真值坐标或误差统计，不能将主观对照当作准确率提升数值，也不能认为遮挡问题已解决。

可以在无摄像头情况下运行合成／模拟测试：

```powershell
py -3.12 -B -W error -m unittest discover -s tests -p "test_pose_observation.py"
py -3.12 -B -W error -m unittest discover -s tests -p "test_motion_features.py"
py -3.12 -B -W error -m unittest discover -s tests -p "test_single_camera_observation.py"
py -3.12 -B -W error -m unittest discover -s tests -p "test_camera*.py"
py -3.12 -B -W error -m unittest discover -s tests -p "test_yolo*.py"
py -3.12 -B -W error -m unittest discover -s tests -p "test_live_camera.py"
```

真实 MediaPipe 1.3.0、官方 Lite 模型与320×240黑帧的 VIDEO API 检查已通过：连续返回 `NO_POSE`，重复时间戳调整正常，单次约9–12毫秒，释放正常。它只证明模型能运行，不能证明人体关键点准确率。SDK 初始化时的 LiteRT／Sparsity／engine 注册诊断日志不自动等同于 Pose 推理失败，应检查观测中的 `pose_status` 和错误字段。

本轮实际执行结果：

- 之前的三表兼容布局版本通过182项相关测试；当前更新后的192项结果见上文。本轮再次核对历史 `camera_motion_2026-12-07.csv` 的SHA-256，仍为 `BFD2FE9C36A5D200727C81D8C42EB48AC2C673A08004B6EAC3D801D0BADAEBD7`，没有改写。
- 真实ESP32 320×240侧面流、YOLO26m／CPU／imgsz320／Pose上限5 Hz，运行90.14秒（ephemeral）：503条采样中502次YOLO成功，1条断流。Pose为244次`OK`、17次`NO_POSE`、241次`SKIPPED`和1次`NOT_RUN`，没有Pose推理错误，实际运行平均13.53毫秒。采样约5.6 Hz，实际Pose约2.9 Hz；配置值是上限，不保证每秒恰好运行该次数。
- 在244次Pose `OK`中，鼻／左右肩分别有243／242／243次可靠标记，左肘171次、左腕123次；右肘0次、右腕1次。左腕91次具有可计算速度，右腕没有连续可靠样本，因此速度为空。以上是模型可靠性与有效性计数，不是定位准确率。
- 用户未留意骨架与动作的逐项对应，因此这轮只确认真实采集运行和缺失状态，**不能声称七项动作测试或骨架贴合准确性已验收**，也未确认那一条自然断流后的物理断电恢复。
- 随后对真实ESP32流注入一次PC端读取失败，依次得到`CONNECTED → DISCONNECTED → CONNECTED → CONNECTED`；YOLO为`OK → NOT_RUN → OK → OK`，Pose同样恢复，Motion从断流状态重新`WARMUP`再`OK`。只顺序打开两个连接，没有第二条并行流；不等同于真实电源重启测试。
- 另曾用合成帧和真实YOLO／MediaPipe模型验证Development三表布局（现需显式选择 split）的端到端写入：4次采样含一次断流和恢复，3份临时CSV的采样UUID关联正确；无图像／视频，临时文件随后清理。这不是当前默认单文件布局的写入结果。

真实摄像头测试均只在内存中处理，没有保存画面或行为CSV。尚需人工逐项对照坐姿、左右手抬放、手机、键鼠、遮挡和离开画面时的可见头肩肘腕位置，以及真实断电／重新通电恢复。当前不生成动作标签或虚构这些场景的定位准确率。

320×240侧面视角容易遮挡远侧手腕／手肘，模型可输出看似合理但不可见的估计点。多人物时人物 ROI 和运动对应关系也可能不明确。没有保存原始画面时无法完整重跑模型复现所有误差；如果后续另行、明确同意保存小段标注片段，应独立管理。本阶段不增加 Hand ROI、手物交互、Temporal Object Tracking、最终 Activity、Task Relevance、AI API 校验或微调。
