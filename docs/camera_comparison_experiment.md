# 本地视觉与 AI 纠正的对照实验

## 逐框判断与整图补漏（2026-12-09）

后续可使用轻量核对窗口：显示完整原图和当前白框的放大图，提问“这是水瓶吗？”。选择 **正确（Y/1）**、**错误（N/2）**、**看不清（U/3）** 或 **框里没物品（0）**；错误时可补充实际类别。模型来源和置信度不显示，每次选择立即保存，可返回修改或关闭后继续。候选类别仍是系统建议，因此这是来源隐藏的辅助人工核对，不是完全盲标。

每张图最后检查整幅画面：输入遗漏类别（中英文均可，用逗号分隔），另外标出无法判断的类别，再点击“已检查整帧，类别已补齐”。只检查候选框不能确认没有漏检；未确认整图完成时，不生成完整主评分。无需重新画框，类别补漏也不会产生虚构的训练框。

两套方案使用同一批原始帧及当时实际采纳的输出，分别统计。同一帧同一类别最多计一次：该方案至少一个对应候选被明确判为正确，才算认对该类别；全被否定则算误认。人工确认的实际类别（含纠正和补漏）未被该方案认对，算漏识别。看不清单列，不自动计对或计错。报告同时显示名称正确率（Precision）、类别覆盖率（Recall）、F1、漏识别及未评估数量；不把单一百分比说成跨环境的整体准确率。旧 IoU 报告与旧类别存在性报告保持不变。

准备入口为 `verification_quick_review.prepare_review(run_dir, sampled_review_dir, output_parent=None)`，复用已按固定时间抽样的原图及同帧运行数据，不调用 API、不训练。启动已准备的核对目录：

```powershell
py -3.12 -m data_collection.Camera.verification_quick_review_gui "核对目录"
```

目录内 `review_manifest.json` 固定原图与候选来源，`answers.json` 保存人工操作和整帧确认；完成后点击“生成对比结果”，在独立的 `evaluations/quick_evaluation_.../` 下生成 `report_zh.md` 与 `summary.json`，不覆盖历史结果。人工逐框判断只验证类别，`bbox_verified=false`，不会自动成为用于训练的框标注。

后续审计说明：本文历史百分比是旧冻结候选上的识别成功比例，包含负候选/UNKNOWN语义及参考框偏倚，不能直接当作整图准确率或模型能力排名，也不适合直接用于90%验收。历史数值和原始数据保留，详见 [评价审计与改进顺序](camera_evaluation_audit_2026-12-08.md)。

正常采集保持现有 YOLO26m、Pose Heavy、Motion 和动态 Hand ROI。独立实验入口使用同一条摄像头流，将同一帧的本地原始检测和 AI 结果关联；不训练或替换模型，不修改其他采集模块。

## 实时试验与保存

```powershell
# 明确同意发送完整画面、保存本地视频与截图后执行
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_camera_comparison.ps1 -UseCloudAI -ModelProfile Standard

```

Standard 使用 GPT-5.4，最多8次、本地估算费用上限US$1。四组动作各30秒，在每组第6秒和20秒附近各选一张源帧进行整帧复核；正常实时采集不受这项实验调度影响。最后保留20秒等待结果。若没有可用候选或来源已经失效，记录跳过，不伪造一次成功测试。

`Vision` 是 **GPT-6.1 Terra／max** 的实验配置。原先16384输出tokens／120秒的配置已在本轮出现超时及推理token耗尽，延长等待并增加至32768输出tokens后，完整结果单张仍需约6–7分钟。因此启动器默认恢复为已验证的 `Standard`；本轮Terra Max使用下文独立离线入口，不把慢速复核冒充实时纠正。输入／输出基础价格为1／5美元每百万tokens，cache-write另有溢价，见[官方模型页](https://developers.openai.com/api/docs/models/gpt-6.1-terra)。原型Vision选项仍保留供显式实验使用，其短超时／token配置不能保证取得完整结果。模型与最高推理强度不等于已证明准确率提高，需要独立人工评价。

Strong 使用 GPT-6.2 Astra、高推理强度、最多8192输出tokens、60秒超时；最多8次、单次预留US$0.60、小时和每日估算费用上限US$5，结果等待延长至60秒。其默认token单价为输入8、输出40美元/百万tokens，见[官方模型页](https://developers.openai.com/api/docs/models/gpt-6.2-astra)。推理tokens计入输出预算，失败不自动重试。模型配置不是准确率保证。

手部／头部／屏幕区域只用于关注位置。AI 必须先利用整张原图的环境、相对尺寸、设备结构、键盘／转轴、手臂延续等可见证据，再识别关注框内物品；不会把原始 YOLO 类别当成提示答案，也不通过局部邻近关系强行推断手机。

实时视频保持实时画面，异步旧框不能直接贴到新帧。每次 API 另存确切来源原图和对照 PNG；`control_plan.json`、`control_schedule.json`、原始观测 CSV、独立复核 CSV、预算和 usage 都保留。录制的重复视频帧表示预览保持时间，不是新的推理。

## 已完成的 2026-12-08 试验

目录：

```text
data/Camera/cameraActivityDataCollection/verification/comparison_runs/
  comparison_20261208T024705Z_80a9692e9d/
```

用户确认四组动作全部完成。真实请求8次，各阶段2次；模型为 `gpt-5.4-2026-03-05`。输入7997、输出4665 tokens，按该模型当时配置的2.5/15美元单价估算共US$0.0899675。没有自动充值或超出次数继续请求。

用户已逐个核对104个候选，其中11个无法可靠判断而排除，剩余93个可评价。按 `camera_object_aliases_v2` 的同义词规则重新计算：本地原始分类正确44个（47.31%）、误分类15个、UNKNOWN34个；源帧离线AI纠正正确53个（56.99%）、误分类24个、UNKNOWN16个。因此本批分类正确率提高9.68个百分点，但错误类别也增加9个，条件精确率从74.58%降到68.83%。同义词映射对所有方案一致应用，人工标签未改变。不能只引用正确率提高而隐去误判增加，也不能当作实时整图准确率或模型总体能力。

原始实时视频139.9秒、1399帧、10 FPS、968×708，已完整解码核查；10组定时原图／对照截图及8组 AI 来源图均校验通过。`artifact_audit.json` 记录来源ID与哈希检查；`comparison_frames.csv` 横向记录8张请求源帧的本地／AI结果、配置和usage，`comparison_detections.csv` 保存逐检测明细。

便于打开的副本：

```text
data/Camera/comparison_exports/comparison_20261208T025438Z_a692a74e/
  live_comparison.avi           # 原始实时录制的逐字节副本
  ai_source_review.avi          # 8张同源帧对照，每张保持4秒；不是连续视频
  source_A_offline_comparison.png ... source_H_offline_comparison.png
  comparison_frames.csv
  comparison_detections.csv
  export_manifest.json
```

本次v4实时逻辑暴露一个问题：整个场景状态 UNKNOWN 会压制其中已经清楚识别的单个物体。后续v5区分完整结构化响应与场景总结，仅采用清楚、可定位的单物体标签；手机自身模糊或拒绝／截断／失败响应仍未知。原试验和视频保持不变；另存的 `SOURCE_FRAME_OFFLINE_AI_CORRECTION` 是基于实际答复的逐物体离线解释，不能冒充当时的实时采用状态。

## 独立人工评分

`verification_scene_review` 将本地与 AI 框合并为104个待核对候选。人工窗口只显示原图、白框和放大区域，隐藏预测类别；每次按键立即保存，可返回修改，U 表示看不清。人工标签不会自动传播到相似帧。

```powershell
py -3.12 -B -m data_collection.Camera.verification_scene_review_gui REVIEW_DIRECTORY
py -3.12 -B -m data_collection.Camera.verification_scene_review score REVIEW_DIRECTORY
```

分别报告：本地原始分类、源帧离线 AI 纠正、实际记录的实时采用。匹配先按 IoU，再以置信度打破平局；人工类别不参与预测选择。手机、相机、水瓶及声明的少量同义词归一化；laptop、TV、monitor 保持不同。没有人工标签时不报告准确率提升，不将 AI 输出当作自己的真值。

这是同一批人工核对候选上的分类评价，包含相关的重复物体观测，并非104个独立物体。两种模型同时漏掉且没有人工补框的物体不在候选中；完整标完104项也不等于完整场景 Ground Truth。没有明确补框并确认完整的帧，不输出整图召回率或mAP。

## 使用相同原图比较更强模型

`verification_saved_frame_trial` 默认只准备 Terra Max 计划，不读取密钥或发送请求：

```powershell
py -3.12 -B -m data_collection.Camera.verification_saved_frame_trial --trial ORIGINAL_TRIAL_DIRECTORY --output NEW_COMPARISON_DIRECTORY --profile terra
```

只有新的次数／费用范围得到确认后才执行：

```powershell
py -3.12 -B -m data_collection.Camera.verification_saved_frame_trial --trial ORIGINAL_TRIAL_DIRECTORY --output PREPARED_COMPARISON_DIRECTORY --profile terra --mode run --ai-verification openai --allow-cloud-vision
```

保持8张原图和 session/frame/sample/时间/哈希；新请求使用新的UUID和试验ID，原始数据不变。发送的是完整原始PNG，旧YOLO标签及人工标签留在本地。预算账本不清零、失败不自动重试，结果、费用、请求配置和来源对照图另存，并标记 `OFFLINE_SAVED_FRAME_REVIEW_NOT_REAL_TIME`。

### Max 推理的等待与中断恢复

本轮 Terra Max 的第一张请求在客户端等待120秒后超时，第二张已开始但未取得结果；已停止后续发送。这两次的实际 usage 未知，各保留US$0.12预算，合计US$0.24，不把超时当作图像识别 UNKNOWN，也不声称未计费。

离线复核可以显式延长客户端等待至600秒，保持 Max、16384输出token上限和 `store:false`。这只延长等待，不自动重试，也不启用云端 Background Mode。恢复必须复用同一个预算账本；已尝试来源不自动重发，8次总上限包含中断请求。最多继续处理其余6个未尝试来源，仍不超过US$1。

若仅有部分来源完成，对模型效果的比较必须使用完全相同的来源子集、人工标签、候选框和评分规则；单独报告API失败及未处理来源，不能把六张结果直接与原来八张的百分比比较。

延长等待后，第三次请求在272.27秒取得响应，但状态是 `incomplete / max_output_tokens`：16384个输出token全部是推理token，尚无识别JSON。输入1175 tokens，包含1172个30分钟cache-write tokens；按官方1/5美元输入/输出及1.25倍cache-write价格估计US$0.083388。此结果属于未完成请求，不能作为“模型认为物体无法识别”的样本。前两次未知费用预留加上本次可核算费用约US$0.323388；原始usage和旧账本记录均保留。

若显式使用 `--reallocate-within-total-cap --offline-max-output-tokens 32768 --max-request-usd 0.21`，可将剩余预算分配给更少的长推理请求。该选项只适用于Terra离线试验，仍保留总共8次/US$1上限、相同账本、Max推理和不重试规则；不会增加总体授权预算。`--max-new-calls 1` 可先验证一张，而不是自动继续消耗全部余额。

`--profile astra` 保留更昂贵的 Astra High 方案，需另外确认US$5上限。Astra 准备计划没有执行过付费请求。新模型及上下文提示同时变化时，对比的是整套方案升级，不能把差异全部归因于模型本身。

API Key 只从进程环境读取；启动器可将用户先前配置的 Windows 用户变量载入本次子进程，不写入命令行、日志或实验文件。私有数据均在被 Git 忽略的 `data/` 中，不自动上传 GitHub。

## Terra Max 本轮实际结果

2026-12-08 实际共发起7次请求，4次返回完整结构化结果（D、E、F、G）。A超时、B中断后没有取得响应、C用尽16k推理额度而没有识别JSON。H未发送：剩余保守预算US$0.158459低于下一次US$0.21预留。未调用Astra。

已知usage估算US$0.601541，另保留未知实际费用US$0.24，保守合计US$0.841541，未超过授权US$1。完整请求平均405.84秒、P95为438.47秒（仅4次，统计不稳定）。

在完全相同的4帧47个人工核对候选上，按v3词义规则：本地19个正确（40.43%），旧GPT-5.4为25个（53.19%），Terra Max为22个（46.81%）；三者均有12个错误类别，UNKNOWN分别16、10、13。本次没有证明Terra Max优于旧AI方案。v3仅新增明确同义词`plastic bottle → bottle`，所有方案一致使用；旧评分版本、人工标签与原始结果均保留。

四帧的候选分类结果不代表总体准确率或整图检测mAP。另有4个Terra新增框尚未人工核对。全部7个已尝试来源（含API失败）的80个候选另有独立系统可用性报告，未混入仅完整响应的质量比较。

本地完整导出位于：

```text
data/Camera/comparison_exports/terra_max_20261208T040432Z_ef40067e/
  comparison_report_zh.md
  classification_comparison.png
  comparison_metrics.csv
  api_requests.csv
  metrics_by_human_class.csv
  local_vs_terra_source_D.png ... local_vs_terra_source_G.png
  local_vs_terra_source_stills_NOT_LIVE.avi
  all_attempted_system_coverage/
  aggregate_audit.json
  analysis_manifest.json
```

该AVI是每张保持4秒的16秒离线静图回放；原139.9秒实时视频保持不变。回放已完整解码，来源哈希与104项人工标签字节一致性检查通过。781项Camera回归测试通过；最后的v3评分/模型元数据修改后，13项针对性测试通过。没有自动commit/push。

## Sol Max 同帧实验（已完成）

独立的 `sol` 配置使用 `gpt-6.2-sol`、`reasoning.effort=max`、32768输出tokens和600秒客户端等待；复用D/E/F/G四张原图，即frame 213、274、323、370，以及同样47个可评价人工候选。全部八张来源原图仍校验哈希。选择、像素、人工标签和评分规则不因模型更换而改变。

Sol标准输入/输出价格为2/10美元每百万tokens，30分钟cache-write输入有25%溢价，见[官方模型页](https://developers.openai.com/api/docs/models/gpt-6.2-sol)。单次保守估算US$0.4096，预留US$0.42；四次最多预留US$1.68。用户在看到本轮最多4次、额外US$2上限的确认后明确要求继续，已记录独立授权并启动首张。此前Terra的US$1授权不用于本轮额外费用；没有充值或自动重试。

准备计划不读取密钥、不调用推理API：

```powershell
py -3.12 -B -m data_collection.Camera.verification_saved_frame_trial --trial ORIGINAL_TRIAL_DIRECTORY --output NEW_SOL_DIRECTORY --profile sol --source-ids D E F G
```

本地已准备的计划：

```text
data/Camera/cameraActivityDataCollection/verification/strong_model_trials/
  sol_max_20261208T041458Z_79721903/
    run_plan.json
    comparison_reference_and_proposed_budget.json
```

获得本轮费用确认后，已先用`--max-new-calls 1`验证一张，完整返回后用`--resume --max-new-calls 3 --max-concurrent 3`在同一账本内处理其余三张。费用在发送前逐次预留，历史调用不清零，默认并发数仍为1。四张均完整返回，没有超时、失败或重试，估算费用共US$0.507778，低于授权US$2。正常Camera和实时Standard默认配置不变，API Key继续仅通过环境变量复用。

相同D/E/F/G四帧47个人工候选：

| 方案 | 正确 | 错误类别 | UNKNOWN | 候选分类正确率 |
| --- | ---: | ---: | ---: | ---: |
| 本地YOLO + Hand ROI | 19 | 12 | 16 | 40.43% |
| 旧GPT-5.4离线解释 | 25 | 12 | 10 | 53.19% |
| Terra Max离线解释 | 22 | 12 | 13 | 46.81% |
| Sol Max离线解释 | 22 | 13 | 12 | 46.81% |

本轮没有观察到Sol Max比Terra Max或旧GPT-5.4更高的候选分类正确率。Sol在唯一一个手机候选上正确，DJI相机候选仍未知；样本数量不足以评价这两类物体的总体准确率。四张实际Sol请求与对应Terra请求逐项核对，除模型名称外，提示词、图片来源、参数、关注区域和输出schema均相同，人工标签未改变。

Sol四次请求耗时183.16–221.61秒，平均208.28秒；Terra相同四张平均405.84秒。Sol首张单独请求，另三张并发；Terra四张串行。这些是本次请求的观测耗时，不是严格串行吞吐率或实时FPS比较。两者均使用Max，仍不适合作为即时纠正的延迟目标。

本地结果：

```text
data/Camera/comparison_exports/sol_max_analysis_20261208T044533Z_0b78efd7/
  comparison_report_zh.md
  comparison_four_way.png
  comparison_metrics.csv
  per_class_counts.csv
  api_requests.csv
  new_boxes_pending_review.csv
  local_vs_sol_source_D.png ... local_vs_sol_source_G.png
  local_vs_sol_source_stills_NOT_LIVE.avi
  analysis_manifest.json
  delivery_manifest.json
```

新AVI为每张4秒的16秒静图回放，已完整解码160帧并校验媒体副本哈希。全部104项人工标签、原始CSV、旧实验和原实时视频保持不变。791项Camera相关回归测试通过。原图与人工标签之外的新增Sol框须独立复核，不能自动成为新的真值；本结果不代表整图mAP或总体真实准确率。没有追加API调用、充值、训练、commit或push。
