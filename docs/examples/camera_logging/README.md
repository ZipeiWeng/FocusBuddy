# 纯合成 Camera CSV 示例

这里的 `synthetic_*.csv` 文件完全手工构造，没有使用摄像头、真实人物、屏幕、实际行为历史或模型输出，可以作为课程报告的 schema 示例。

**当前 `camera_v2` 示例是 `synthetic_samples.csv`：每天一份 CSV，每次采样一行；全部原始框放在该行的 `detections_json` 列，处理后的活动使用独立列。**

- 使用虚构的 `2099-01-01` 时间、固定合成 UUID、`synthetic_yolo_fixture.pt` 模型名和 `synthetic` 库版本。
- 第一个样本有 `person` 和 `bottle` 两个框。即使实验者假设 `bottle` 是一次手机误检，Raw 文件仍保留 `bottle`，Activity 只表达当前规则看到了人，不能自动修正类别。
- 第二个样本成功推理但零检测，仍有一行，`detection_count=0`、`detections_json=[]`。
- 第三个样本模拟推理失败，人／手机、检测数和 `detections_json` 留空，Activity 为 `UNKNOWN`。

JSON 数组中的 `sample_id` 和 `timestamp_utc` 与所在 CSV 行一致。先用 CSV 解析器读取，再用 JSON 解析器读取 `detections_json`；不要直接按逗号拆分。

`synthetic_observations.csv`、`synthetic_detections.csv`、`synthetic_activity.csv` 保留为**旧 `camera_v1` 三表结构的历史示例**，新 Logger 不再生成这三张表。它们只演示旧版如何用 `sample_id` 与 `timestamp_utc` 关联，不是当前输出格式。

类别 ID、坐标、耗时和置信度仅演示字段，不是模型质量、真实精度或真实性能指标。不要用真实采集 CSV 替换这些文件后提交；私人记录保留在被忽略的 `data/` 目录中。
