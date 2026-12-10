# Phase 3：Dynamic Hand ROI 最小版本

正常 Single 采集暂定使用 **Pose Heavy + Dynamic Person Crop + Reliability Filtering**；Full 仍可显式选择。这是输出覆盖和性能之间的实验选择，最新 25 帧 AI 参考不可靠，不能据此声称 Heavy 的真实定位准确率更高。本阶段不调用 AI API、不微调权重、不进行手物交互或最终活动分类。

## 运行

沿用已有 Python 3.12、OpenCV、Ultralytics、MediaPipe 和 YOLO26m。Heavy 权重已在当前电脑存在；新电脑可显式准备：

```powershell
py -3.12 data_collection/Camera/prepare_pose_model.py --variant heavy

# 正常采集，显示 full-frame 检测、可靠骨架及手部 ROI
py -3.12 data_collection/Camera/live_yolo.py --imgsz 320

# Full 可选，其他处理规则保持一致
py -3.12 data_collection/Camera/live_yolo.py --imgsz 320 --pose-model data_collection/Camera/models/pose_landmarker_full.task

# 完全使用全画面 Pose
py -3.12 data_collection/Camera/live_yolo.py --imgsz 320 --pose-input full_frame

# 关闭 Hand ROI，兼容原 Phase 2 单文件 v3
py -3.12 data_collection/Camera/live_yolo.py --imgsz 320 --no-hand-roi

# 原三模型 YOLO Benchmark：不加载 Pose，不运行 Hand ROI
py -3.12 data_collection/Camera/live_yolo.py --mode benchmark --imgsz 320
```

默认仍使用一条 ESP32 流 `http://192.168.1.190:81/stream`，地址变化时加 `--camera-url`。YOLO26m 只加载一次，同一帧依次用于全画面检测、Pose 和零到两次手部裁剪检测。Hand ROI 保留每帧全画面基线，因此开启时要求 `--yolo-fps 0`；Pose 可以降频，但被跳过的帧没有当前腕点，只保留全画面 YOLO。

## 腕点缺失时的回退

| 当前帧证据 | 处理 |
| --- | --- |
| 两只手腕通过现有可靠性检查 | 左右各生成一个动态 ROI |
| 仅一只可靠 | 只生成该侧 ROI，另一侧保留未知及拒绝原因 |
| 两只均不可靠、Pose 跳过/失败/无人 | 不生成 ROI，保留同帧全画面 YOLO |
| 人物身份不明、来源帧/像素不符、镜头运动可疑 | 不使用这些腕点，保留全画面结果 |
| 单个 ROI 推理或坐标映射失败 | 保留错误和原始返回，另一侧及全画面不受影响 |
| 摄像头断流 | `NOT_RUN`，空值表示未测量；不复用上一帧腕点 |

“回退”不表示双手空闲或没有手机。全画面 YOLO 始终先运行，回退通常复用它的当前结果，不额外重复一次全画面推理。

ROI 以可靠腕点为锚；有可靠同侧肘点时，用前臂长度决定尺寸，并沿前臂方向向手侧适度偏移。缺少肘点时只使用已有身体/图像尺度，不虚构肘坐标。默认尺寸倍数 2.4，边长限制为图像短边的 0.20–0.65；可通过 `--hand-roi-size-multiplier`、`--hand-roi-min-fraction`、`--hand-roi-max-fraction` 配置。边界裁去的侧别有明确记录，没有固定桌面坐标。

腕点必须是当前帧、当前会话、相同像素哈希对应的 `RELIABLE` 点，并具有有限、画面内的 `analysis_x/y`。仅 visibility 高不足以准入；不缓存腕位置，也不按屏幕左右交换人体身份。

## 安全人物裁剪与右臂审计

正常采集使用安全裁剪入口，旧受控 Pose Benchmark 仍保留原裁剪实现：

- 当前人物框动态加留白；请求留白被源图边界裁去或人物触边时，直接使用全画面 Pose。
- 若合法裁剪后的当前 Pose 失败、腕点缺失/分数不足、上肢或可用手部点接近裁剪边缘，最多做一次同帧全画面 Pose 重试。
- 初次裁剪结果、重试结果和各自耗时保留在 `pose_config_json.pose_input_attempts`；选中输出仍保留 `model_x/y/z`、源图坐标、visibility/presence 和过滤原因。总推理耗时包含两个实际调用。
- 全画面回退不能恢复源图外的手或低分辨率中不存在的细节。

[右臂审计](phase3_right_arm_audit.md)区分了模型低 visibility、链支撑拒绝、身份不确定和裁剪证据。Heavy 右肘 21/21 帧低 visibility，最大约 0.034；右腕唯一分数合格的 frame 153 又因肘部支撑不足被拒绝。没有依据全面放宽阈值，本次保持原阈值和过滤规则。

## 一份 CSV 保存全部来源

开启 Hand ROI 后，在原有目录按 UTC 日期追加：

```text
data/Camera/cameraActivityDataCollection/camera_observations_v4_YYYY-MM-DD.csv
```

v4 保留原 v3 的 YOLO、Pose、Motion 字段，并增加 `hand_roi_status`、`hand_roi_fallback_reason`、ROI 数量、额外推理/处理耗时、`hand_roi_json` 和 `hand_roi_comparison_json`。不向旧表头追加新列，不改写或迁移历史 v3、原始 Camera CSV 或旧实验。

- `yolo_detections_json`：完整全画面原始检测，来源 `full_frame`。
- `hand_roi_json.rois[*].raw_detections`：该裁剪内的完整模型返回，坐标仍在 ROI 空间。
- `mapped_detections`：另存映射到原图的框，来源 `left_hand_roi` 或 `right_hand_roi`；同时保留 ROI 坐标和映射状态。
- 各来源保存所有类别、置信度、模型名称、阈值、时间及共享 session/sample/frame 标识；不会把 bottle 自动修正为手机。
- 同一物体可能出现在全画面与多个 ROI 中。这些是不同检测观察，不能把全部框条数相加当作物体个数。

表头检查和写入锁防止错误追加与交叉写行。`minimal` 只保留状态、计数和比较摘要；`ephemeral` 仅内存分析，不创建历史或媒体文件。Hand ROI 的 v4 只支持单文件布局；旧 split 分析可显式使用 `--no-hand-roi --camera-csv-layout split`。

## 手机候选对照与额外耗时

同一源帧的 full-frame 与 Hand ROI 使用同一 YOLO 模型、confidence、IoU、imgsz 和后处理配置；只改变模型看到的输入区域。原始输出全部保留，比较字段通过原图坐标 IoU 关联手机候选，对重叠 ROI 的候选分组不会改变原始记录。

`full_frame_phone_count`、`roi_phone_count`、`roi_only_phone_candidate_count` 只反映模型候选差异。没有独立的手机真值及位置核验时，不能将新增候选当作正确补检，更不能据此计算 Precision/Recall。

`hand_roi_additional_inference_ms` 为额外 YOLO 调用耗时之和；`hand_roi_processing_ms` 包括区域生成、调用与映射；`capture_config_json.pipeline_processing_ms` 记录当前视觉流水线时间。PC 收帧至写入的年龄在 ROI 完成后更新，不是硬件曝光至显示的端到端延迟。

预览中的橙/蓝 ROI 框区分左右手，`ROI ...` 标签属于裁剪检测；普通检测框仍为全画面结果。底部显示当前回退原因、额外推理毫秒及全画面/ROI 手机候选数。P 切换骨架，Space 冻结显示，Q/Esc 退出。

## 显式保存测试视频与截图

常规命令默认不保存画面。本次用户明确要求保留证据，可启用：

```powershell
py -3.12 data_collection/Camera/live_yolo.py --imgsz 320 --pose-fps 0 --display-scale 1 --record-test-video --test-snapshot-interval 15 --test-action-prompts --max-seconds 80 --close-preview-on-finish
```

录制标注预览 AVI，同时每 15 秒保存少量同帧原图与标注 PNG。黄色提示按 20 秒一组显示单手手机、双手手机、放下并遮挡、离开画面；提示写入配置但不是自动识别的活动标签。`--max-seconds` 限制采集时长，默认 0 不限时；也可用原有 `--max-frames` 限制记录条数。可按 S 另存当前显示帧。测试媒体放在 `data/Camera/cameraActivityDataCollection/camera_test_media/` 下的新独立目录，附采样关联清单；`--test-media-dir` 可指定目录根。图片/视频仅本地保存，目录和媒体扩展名均被 Git 忽略。

编码 FPS 由 `--test-media-fps` 控制，低推理频率时按墙钟时间重复上一显示帧，避免视频快放；重复的视频帧不代表额外模型推理。默认只录带标记的预览视频，截图包含原图便于核查。视频编码遇到奇数尺寸只在右/底补黑边，截图尺寸保持原样。媒体 `frames.jsonl` 保留每次实际采样时刻；显式 close 收尾时，manifest 的末次时间包含录制截止时间。`ephemeral` 与录制选项不能同时使用。

## 测试

```powershell
py -3.12 -B -W error -m unittest discover -s tests -p "test_hand_roi*.py"
py -3.12 -B -W error -m unittest discover -s tests -p "test_phase3*.py"
py -3.12 -B -W error -m unittest discover -s tests -p "test_camera_phase3_live.py"
py -3.12 -B -W error -m unittest discover -s tests -p "test_camera_test_media.py"
```

合成测试验证单侧/双侧/缺失腕回退、旧帧拒绝、坐标映射、异常与未知区分、原始标签保留、同一模型/摄像头复用、UTC/并发/旧 CSV 保护及三种模式。它们不验证手机真值或人体定位准确率。短实测结果及媒体文件以本次运行报告为准。

## 2026-12-07 本地实测结果

第二轮会话 `f63b018faf6a4d1c8d3d07446fb1522c` 保存 243 次实际采样，视频时长 58.3 秒、4 组同帧原图/标注截图。视频按 10 FPS 编码，重复显示帧不计作新的推理采样；源采样约 4.17 FPS。摄像头全程连接，164 帧运行左手 ROI，79 帧保留全画面回退，未使用不可靠的右手坐标。预设动作提示仅记录到第 1–3 段，不能据此宣称四段受控动作均已验证。

在同一批 164 个 ROI 成功帧中，全画面有 18 帧返回手机候选，ROI 有 9 帧，未出现 ROI 独有手机候选。18 个全画面候选框均位于对应 ROI 内，因而目前不能把差异简单归因于裁剪没有包含候选区域；也不能在没有人工真值时把候选框当作真实手机。ROI 额外推理平均 76.39 ms、P95 89.07 ms，本轮没有证明手机检测有所改善。

[第二轮报告](../data/Camera/cameraActivityDataCollection/phase3_tests/f63b018faf6a4d1c8d3d07446fb1522c/report.md)包含完整计数、耗时、限制及本地媒体路径。第一轮数据和媒体另存保留，未覆盖。两轮视频均已在本地完整解码检查，截图与采样标识、哈希及时间对应检查通过。Camera/Pose/YOLO/Motion/Hand ROI/媒体及离线 AI 工具回归共 470 项测试通过；本阶段云端 AI 请求为 0。旧 Camera CSV 与原 Pose Benchmark 文件的 SHA256 对照保持一致。
