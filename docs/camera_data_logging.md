# Camera 数据记录

Camera Logger 保持 ESP32-S3 MJPEG → OpenCV → 本地 YOLO 的采集流程，默认模型仍为 `yolo26m.pt`。记录层现在按用户选择，使用**每天一份 CSV、每次采样一行**；原始模型观测和处理后的活动用不同列保留。没有新增或替换检测、Pose、Hand ROI、追踪、机器人或跨设备判断算法。

## 三层含义

| 层 | 含义 | 当前实现 |
| --- | --- | --- |
| Raw Model Observations | Ultralytics 返回的 `Results` 中的结构化检测，尚未经过 FocusBuddy 的关注类别筛选 | 观测元数据保留为独立列，全部返回框放进同一行的 `detections_json`；`bottle` 等错误类别也原样保留 |
| Processed Camera Activity | 根据检测、图像变化等得到的活动证据 | 沿用当前可见人／手机与粗粒度运动规则，单独保存处理版本及不确定性 |
| Future Multi-Source Fusion | 联合 Camera、PC、Browser、Phone 判断任务相关性 | 留给后续独立模块，不在 Camera Logger 中判断工作、分心或任务相关性 |

这里的 **Raw 不是神经网络未经阈值／NMS处理的原始张量，也不是原始图像或视频**。它是模型及框架完成置信度过滤、最大检测数限制和相应后处理后返回的结果。不能从这些记录恢复被阈值或 NMS 丢弃的候选框。

YOLO26 支持 NMS 路径及可选的端到端 NMS-free 路径，不能把所有结果都笼统称为“NMS 后的框”。日志通过 `postprocess_mode` 记录能确认的实际路径；无法确认时保留未知。参考 [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) 和 [Predict 文档](https://docs.ultralytics.com/modes/predict/)。

## 运行与三种模式

从项目根目录运行，原命令仍有效；默认使用 `development`：

```powershell
py "data_collection/Camera/camera_motion_logger.py" --max-samples 30
py "data_collection/Camera/camera_motion_logger.py" --recording-mode minimal --max-samples 30
py "data_collection/Camera/camera_motion_logger.py" --recording-mode ephemeral --no-preview --max-samples 30
```

| 模式 | 磁盘上的行为数据 |
| --- | --- |
| `development` | 一份 `camera_samples_YYYY-MM-DD.csv`，包含观测、全部检测框 JSON 和处理后的活动 |
| `minimal` | 同一份文件、相同表头，只填活动与基本状态；原始观测／模型配置和 `detections_json` 留空 |
| `ephemeral` | 仅内存分析，不创建数据目录、锁文件或 CSV，也不输出逐样本行为记录 |

`recording_mode` 列说明每行采用的模式。同一天从 development 切到 minimal 时仍追加到同一份文件，不产生另一份表；模式只控制之后写入的内容，不清除文件里已经保存的 development 记录。

三个模式均不保存原始画面、截图、裁剪图或视频，也不新增自动录制功能。YOLO 的媒体、文本、裁剪及可视化落盘选项显式关闭。`ephemeral` 仍可显示内存中的当前预览；本地权重加载、首次权重下载或第三方 SDK 必要的配置／缓存文件不属于活动历史，因此不能把该模式理解为整个 Python 进程完全没有文件访问。

`--data-dir` 可指定新的输出目录；默认是：

```text
data/Camera/cameraActivityDataCollection/
```

预览仍支持空格冻结／恢复，冻结仅影响显示，采样继续。默认有限采样结束后保留画面供人工截图；`--close-preview-on-finish` 可自动关窗。人工截图是用户主动操作，不是 Logger 自动保存图像。

## 采样、模型配置与过滤

- `--interval` 默认 `1.0` 秒，是目标推理间隔，不是保证每秒恰好一次。摄像头持续读帧，间隔内不推理的帧数汇总为 `frames_skipped`，避免给每个视频帧制造一条推理记录。实际频率受推理耗时和网络影响。
- `--conf` 默认 `0.25`，`--imgsz` 默认 `640`。`--iou` 未指定时沿用安装的 Ultralytics 默认，显式提供时才传给模型。已检查的本机版本为 `8.4.229`，预测默认 IoU 为 `0.5`、最大检测数为 `1000`；日志优先记录运行时实际有效值，未知值留空，不将该版本默认当作跨版本保证。
- 不给 YOLO 传入 FocusBuddy 的类别白名单。`detections_json` 保留模型返回的所有类别、坐标和置信度；日志阶段不会把 `bottle` 改成 `cell phone`。
- 处理层仍关注 `person`、`cell phone`、`keyboard`、`laptop`、`mouse`、`book`，其中当前 Activity Type 根据人／手机可见性产生。其他原始类别不因处理层不使用而丢失。
- 图像运动量仍是缩小至 `160×120` 后的相邻观测灰度差。人物区域运动使用当次人物框裁剪相邻观测；`--motion-threshold` 默认 `0.02`，只是待校准的图像变化阈值，不是经过验证的行为分类置信度。
- 当前实际文件中没有 Pose、Hand ROI 二次检测、物体追踪或时序融合窗口。因此本次不宣称已有这些能力，也没有加入固定机位坐标假设。

## CSV 与关联

schema 版本为 `camera_v2`。只写入 `camera_samples_YYYY-MM-DD.csv`，每次采样或异常／跳过尝试一行，多个物体不会增加采样行数。文件按观测的 **UTC 日期**分区，时间为带 `Z` 的 UTC 毫秒时间戳，`sample_id` 为每次尝试新生成的 UUID，跨程序重启不会重用简单计数器。

统一表头固定为 37 列，按用途分组如下：

| 列组 | 字段 |
| --- | --- |
| 关联、模式与状态 | `schema_version,timestamp_utc,sample_id,recording_mode,camera_status,sampling_status,inference_status` |
| 处理后的活动证据 | `activity_type,motion_state,evidence_source,confidence_status,processing_version,uncertainty_reason,person_detected,phone_detected,person_motion_score` |
| 原始模型观测与配置 | `raw_person_detected,raw_phone_detected,motion_score,frame_width,frame_height,model_name,inference_ms,capture_fps_observed,detection_count,interval_seconds,motion_threshold,confidence_threshold,iou_threshold,imgsz,max_det,postprocess_mode,detection_stage,frames_skipped,ultralytics_version,error` |
| 全部检测框 | `detections_json` |

`person_detected`／`phone_detected` 是处理层的值；`raw_person_detected`／`raw_phone_detected` 是直接依据模型返回类别取得的观测值。两者独立保存，例如后续活动处理失败时，仍能保留已经取得的原始检测。`person_motion_score` 保存已经计算的人物区域运动证据。

`detections_json` 是 JSON 数组，每个元素保留 `schema_version,timestamp_utc,sample_id,detection_index,class_id,class_name,confidence,bbox_x1,bbox_y1,bbox_x2,bbox_y2,model_name,tracking_id,detection_stage`。JSON 的时间／ID 与所在 CSV 行一致，`detection_index` 定位其中的单个返回框。当前 `detection_stage=full_frame`，坐标对应原输入帧像素；不要把未来不同 ROI 或模型阶段的框直接相加当作不同物体。未来接入 ROI／Pose 时需显式记录阶段和坐标参考，再单独处理重叠关系。

development 下，成功零检测仍有一整行，`detection_count=0`、`detections_json=[]`。原始检测未知的失败样本，其检测数量和 JSON 留空；minimal 的 JSON 同样留空表示本模式未持久化明细，可结合 `recording_mode` 和状态列区分。断流、推理或处理失败时，不能确认的人／手机字段留空，活动为 `UNKNOWN`，不把异常写成 `person_detected=0` 或“无人”。后续活动处理失败不会丢弃已经取得的全部框。

读取时先用 CSV 解析器取整行，再解析 JSON 列，避免按逗号直接拆分：

```python
import csv
import json

with open("camera_samples_2026-12-07.csv", encoding="utf-8-sig", newline="") as stream:
    for row in csv.DictReader(stream):
        detections = json.loads(row["detections_json"]) if row["detections_json"] else None
        # [] = 已知零检测；None = 本行未保存／无法取得检测明细。
```

正常状态为 `sampling_status=OBSERVED`、`inference_status=OK`。异常分为 `CAPTURE_ERROR`、`PREPROCESS_ERROR`、`INFERENCE_ERROR`、`OUTPUT_ERROR`、`PROCESSING_ERROR`；其中模型未运行时为 `NOT_RUN`、模型运行失败为 `ERROR`，模型已返回而后续失败时仍为 `OK`。采样途中收到键盘中断时以 `INTERRUPTED` 保留未知结果再退出。算法故障保留 `camera_status=CONNECTED`，不冒充摄像头断网。

正常采样间隔中的跳帧采用 `frames_skipped` 聚合。退出前尚未用于推理的剩余帧会以跳过状态记录，不伪造检测数；不为每个有意跳过的视频帧调用 YOLO。`--max-samples` 控制采样次数，错误／跳过记录可能使总记录行数与该参数不同。

Activity Type 是当前规则的视觉证据，例如 `PERSON_VISIBLE`、`PERSON_AND_PHONE_VISIBLE`、`PHONE_VISIBLE_ONLY`、`NO_PERSON_DETECTED`、`UNKNOWN`；“未检测到人”是模型结论，不是真实无人证明。Activity 的 `confidence_status` 与 `uncertainty_reason` 单独表达不确定性，不把某个检测框的置信度冒充“正在工作／分心”的置信度。

当前处理版本为 `camera_cues_v1`；成功执行规则的 `confidence_status=UNVALIDATED_HEURISTIC`，未知活动为 `UNKNOWN`。`uncertainty_reason` 会标明 `no_person_returned_by_detector`、`motion_unavailable`、异常类型或 `stopped_before_next_observation` 等依据。

## 历史兼容与隐私

历史 `camera_motion_*.csv` 及三表版 `camera_observations_*`、`camera_detections_*`、`camera_activity_*` 均保留，不删除、不覆盖、不改名、不自动迁移。新版只追加新的 `camera_samples_*` 文件，保留旧写入辅助接口供既有调用使用。目标新文件的表头若与 `camera_v2` 不一致，写入器报错拒绝追加，避免混合列定义。追加受到线程／进程文件锁保护；CSV 仍不是数据库，分析时应检查行、JSON、ID 和状态的完整性。

`data/` 已由 `.gitignore` 排除；另外忽略了复制到其他位置的 `camera_samples_*` 及旧四类 Camera CSV，专用 `camera_debug/`、`camera_snapshots/`、`camera_frames/` 目录，以及本地 Ultralytics `runs/` 输出。不要把真实人物、屏幕、私人场景或行为数据复制进公开文档目录。

课程分享可使用 [`examples/camera_logging/`](examples/camera_logging/) 中明确标注的**纯合成示例**，只演示关联和误分类审计，不来源于真实摄像头。若确需真实课程测试片段，必须先取得明确同意，在独立受控目录少量保存并标注，不纳入默认 Logger，也不要自动提交到 GitHub。

不保存画面能减少隐私暴露，但限制可复现性：可以重跑基于已记录框的过滤／活动规则，不能用记录重新运行完整视觉模型，也无法恢复阈值之前的候选、漏检细节或重新检查画面内容。

## 可重复验证

```powershell
py -3.12 -B -W error -m unittest discover -s tests -p "test_camera*.py" -v
```

测试使用模拟摄像头、模型和临时目录，覆盖单文件及 JSON、多类别、错误类别保留、零检测、异常与关联、同日模式切换、三种模式、历史文件不变和不保存媒体。模拟端到端测试不代表真实 ESP32 网络、低分辨率检测准确率、模型推理耗时或实机隐私流程已经验证。
