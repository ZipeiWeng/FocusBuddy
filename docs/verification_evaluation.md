# 离线复核评价与后续训练接口

## 训练准备与新视频前后对比

### 系统采用规则：本地先采用，有效 AI 返回后接替

两个启动入口现在显式选择 `--verification-operational-policy local_then_ai`。它改变系统输出中当前采用的 `objects[].object_identity`，不只是画面文字：

1. 有当前本地检测、没有有效 AI 结果：系统采用当前本地类别，保留真实 confidence，来源为 local/local_fallback，`provisional=true`。低于复核阈值仍会正常申请 AI，不因为先采用本地而停止复核。
2. 有通过来源及连续性检查的 AI 结果：采用 AI 类别；同一物体的有效缓存继续采用 AI。
3. 外观变化、物体替换、追踪中断或缓存失效：重新采用当前本地检测，按原有触发规则申请复核。不能仅凭位置相近沿用旧标签。
4. AI 模糊、失败或预算不足而当前本地仍有检测：系统仍可采用本地候选，同时保留 AI 不确定/不可用状态。当前本地也没有检测时，不虚构物体。

原来内部验证状态保存在 `verification_identity`；原始 YOLO、AI 原始建议及过滤结果分别保留。采用本地或 AI 标签都不等于人工真值。通用引擎默认保留 conservative，避免静默重新解释历史测试；新的正常采集及四阶段实验入口显式启用上述规则。

整体比较的两条路径是相同帧上的「本地 YOLO + Hand ROI」和「同一套本地结果 + AI 接替/缓存」，不是只比较 AI 成功返回的几张图。Development 记录每个实际模型处理帧的 `current_predictions`：完整原始本地检测 `raw_local_predictions`、使用相同空间去重规则的纯本地基线 `local_predictions`、系统当时实际采用的 `effective_predictions`、来源及 frame/sample/hash。等待、错误、UNKNOWN、预算回退、缓存和换物都计入；不能把迟到 AI 的答案回填到早先的实时帧。

完整摄像头录像包含未运行模型的接收帧；记录率约 1 Hz 时不能将约 5 Hz 接收画面假称为都有模型判断。没有逐帧人工参考标注时，可以报告所有记录的采用来源和覆盖情况，但准确率保持 null；少量人工标注只代表对应样本，不能当作整段视频准确率。旧历史记录没有上述字段时明确标为无法还原，保留原文件，不从事后 AI 图片补造实时状态。

逐帧选择结果位于原 `verification/camera_verification_v1_YYYY-MM-DD.csv` 的 observation 行 `evidence_json.current_predictions`，未更改 CSV 表头。正常入口使用共享 verification 目录；对照入口使用每次实验独立目录。精简/ephemeral 模式继续遵守原有隐私保存规则，完整逐帧评价使用 development。

```powershell
# 新采集结果：统计所有实际模型处理帧，不发起 API 请求
py -3.12 -B data_collection/Camera/evaluate_live_pipeline.py --evidence-csv "你的实验目录/verification/camera_verification_v1_2026-12-08.csv"
# 有独立人工参考后，再加入 --references "human_frame_references.json"
```

新报告写入 `data/Camera/cameraActivityDataCollection/verification/live_pipeline_evaluations/evaluation_<UUID>/`：`frame_predictions.csv`、`summary.json`、`report_zh.md`。人工参考需绑定 session/frame/sample/UTC/图像像素 hash，标明人工来源、reviewer、annotation_id，并明确是否整帧已标完整。部分标注帧的未标区域不能当作负例；没有完整标注的旧视频不能直接给出整段视频准确率。

本次 Camera 全回归 1053 项通过，随后界面说明文字的 57 项相关回归也通过。新采用规则已通过模拟时间、异步 Future、当前帧 CSV 持久化、画面选择和全程评分测试，未重新录制真实动作视频。只读导入上一轮真实日志的 198 条旧观测成功，全部明确标记为缺少新运行预测字段，4 条事件不冒充视频帧；旧 CSV 保持原样。CSV 导入支持受限 16 MiB 大 JSON 字段，退出或异常后恢复 Python 原字段限制。

#### 后续实机验证：14:37–14:40 UTC

用户确认直播持续更新、四组动作全部完成。本轮 260 个模型处理帧均有实际采用记录，共 1029 个实体候选，其中 948 个采用本地结果、81 个采用 AI 缓存。缓存均为 `bottle`，本地原来同样为 `bottle`；逐实体比较类别变化为 0。由此可以确认系统先采用本地并安全复用部分 AI 证据，但本轮没有呈现分类纠错收益，不能宣称准确率提高。绝对识别率仍缺少独立人工参考。

4 次完整 API 回复耗时为 36.518、34.646、26.586、42.601 秒，估算合计 US$0.061292。含此前测试累计估算 US$0.2834105，尚未做供应商账单核对。11 个目标中 8 个因 track 消失或 generation 变化而未应用到当前物体。全部原录像 1586 帧和直播对照录像 1550 帧均完整解码；采集队列丢弃、已记录断流及写入错误均为 0。固定帧率补帧不能算额外模型推理。

实录、16 组直播截图及全程评价保存在 `data/Camera/comparison_exports/local_then_ai_20261208_92b7269de1/`；`selected_ai_sources/` 中 4 组事后源帧对照不能当作当时的直播改进。

新增小工具 `scripts/prepare_live_pipeline_review.py` 可直接从已保存的 PNG 准备独立人工核对：每组动作固定抽取约第 10/20 秒的两张，共 8 张，不依据 AI 是否成功挑帧，核对 CSV 身份与 PNG/像素双哈希。复用现有 `verification_independent_review.py gui`，初始只有空白原图、没有模型框或模型类别；purpose 为 `live_pipeline_evaluation`，不作为训练授权。导出只接收人工明确完成、有审核来源的标签，未标或不完整样本明确排除。工具 3 项合成测试通过，默认不打开 GUI、调用 API 或重录画面；8 帧的结果只能代表对应样本，不能当作全视频准确率。

### 实时画面更新与计时排查（2026-12-08，后续更新）

当前云端路径是异步整图复核，尚未达到本地 YOLO 的逐帧速度。最近四次正式请求的完整返回耗时为 19.5–40.9 秒，平均 30.2 秒。左右画面虽共用源帧，但新的实时画面已变化时，不能把旧图的框直接贴上去。原来 `learning_comparison` 的四阶段实验还会在每阶段约第 19–22 秒选帧，每阶段最多一次请求；连续使用应启动 `start_camera_live.py` 的 adaptive 模式，而不是四阶段实验入口。

本次修正普通启动入口的追踪间隔：本机 YOLO + Heavy + Hand ROI 实测约 1 Hz，通用的 0.8 秒间隔可能导致连续采样之间重建 Track ID。入口现配置为 3 秒；外观、generation、消失重现和来源匹配规则保留。模拟 1–2 秒采样的回归验证：同一物体可在异步回复后更新当前框，换物体或失去连续性仍拒绝旧回复。没有为了显示标签而把旧框画到新物体上。

以下是2026-12-08的 Sol 延迟实验配置及原始结果。2026-12-09后默认 live／live-compact 已按用户要求切换为 Astra + medium；下列历史测量不代表新默认模型的速度或准确率：

| 配置 | 模型 / 推理强度 | 输出协议 | 输出上限 |
| --- | --- | --- | --- |
| live | Sol / medium | 原 concise JSON | 8192 |
| live-compact | Sol / medium | 等价短键 JSON，收到后还原原合同 | 8192 |
| live-fast | Sol / low | 等价短键 JSON，收到后还原原合同 | 4096 |

短键协议保留所有类别、坐标、visibility、uncertainty、null 和 32 个对象上限，整图和同帧细节视图不变。`low` 是速度实验，不保证与 `medium` 有相同识别质量；`max_output_tokens` 只是含推理在内的输出预算，不是延迟承诺。原离线 Max 配置不变，不会自动升级或重试。实现依据[官方延迟优化指南](https://developers.openai.com/api/docs/guides/latency-optimization.md)，其建议同时评价耗时与任务质量。

复用正式实验同一原图 `frame_id=37` 的两次新增云端计时（没有重新连接摄像头）：

| 设置 | 完整请求耗时 | 输入 / 输出 / 推理 tokens | 本地估算费用 |
| --- | --- | --- | --- |
| 原正式 live，历史参考 | 40.941 s | 见原事件记录 | 原实验已计费 |
| live-compact | 27.938 s | 1419 / 836 / 261 | US$0.011198 |
| live-fast | 8.250 s | 1419 / 504 / 0 | US$0.007878 |

每种设置只有一次同源观测，执行时间和服务负载不同，不能据此推断稳定 p50/p95。两次新增回复对手中物体都保留 ambiguous，而历史回复曾给出手机候选；因此不能宣称提速后准确性不变，也不自动将 fast 设为默认。新的 `timing_ms` 将客户端准备、完整 HTTP 往返、校验和总耗时分开：两次 HTTP 往返分别为 27.932 秒和 8.233 秒；准备仅约 4–5 ms、校验不足 1 ms。HTTP 时间包含网络、服务端处理及完整响应读取，不是单独的模型推理时间。两次新增估算合计 US$0.019076，此前授权 US$1 的本轮测试累计估算 US$0.2221185。原始试验与媒体均未重写。

```powershell
# 只核对快速配置，不读密钥、不打开摄像头、不调用 API
py -3.12 -B scripts/start_camera_live.py --ai-verification openai --allow-cloud-vision --profile live-fast --prepare-only
# 显式使用可选快速配置；整图上传、费用上限和连续采集约束仍适用
py -3.12 -B scripts/start_camera_live.py --ai-verification openai --allow-cloud-vision --profile live-fast
```

结果明细位于 `data/Camera/comparison_exports/latency_comparison_20261208/`；两次完整结果分别保存在 `latency_compact_medium_20261208_01/` 和 `latency_compact_low_20261208_01/`。没有新动作视频、训练或模型权重更新。本地 Camera 回归共 1017 项通过；真正连续实时更新的速度与准确性仍需独立实测，不能把模拟追踪测试当作真实视觉准确率。

### 实时延迟修复（2026-12-08）

实测 Max 用了约 1.2–1.5 万个 reasoning tokens，四帧耗时 315–417 秒。当前把实时和离线参数分开：实时使用同一个 Sol 模型的 `medium` 推理、`concise` 指令、8192 输出 token 和 60 秒网络等待；离线 `offline-max` 保留 Max / 32768 / 600 秒。短输出保留完整物体 schema 和 32 个观测上限，不通过丢弃类别或猜测未知来提速。输出上限包含推理 tokens，若响应不完整则保持不可用，不消费半截标签。调整依据[官方延迟优化指南](https://developers.openai.com/api/docs/guides/latency-optimization)；配置改变后必须实测延迟并另行核对准确性，不能声称质量已经等同于 Max。

普通实时入口走现有 adaptive 引擎，保留同源请求合并、同一有效 track 的去重与缓存，默认并发 1、待处理队列最多 2。连续使用的预算和人工识别记忆放回原 `verification/` 目录；不会每次启动重置预算。原来四阶段对比入口仍用于受控实验，不能把其 `always_per_event` 当作正常的自适应调用率。

```powershell
# 检查配置：不会打开摄像头、读密钥或调用 API
py -3.12 -B scripts/start_camera_live.py --ai-verification openai --allow-cloud-vision --prepare-only
# 本地模拟复核，不收费；测试实时界面
py -3.12 -B scripts/start_camera_live.py --ai-verification mock
# 用户明确启用云端后才发送图像；默认不保存录像/截图
py -3.12 -B scripts/start_camera_live.py --ai-verification openai --allow-cloud-vision
```

实时画面默认 `--verification-source-view live`，等待 AI 时摄像头继续更新，显示 pending 和实际推理配置；按 L 可查看其真正分析过的旧源帧及同帧对照，再按 L 回到实时。旧框不能叠到无关新帧上。回看缓存沿用 300 帧及 64 MiB 图像数组上限，按精确请求身份优先保留在途、排队中的源帧，之后保留最新可回看结果；没有另存图像。极端内存不足时明确显示源帧不可用并回到当前画面。退出时先关闭摄像头和预览，再收齐已发出请求；后台等待有明确提示，队列不会继续发新请求。Max 只在明确选择离线配置时运行，不自动升级请求或收费重试。

可以先对一张已保存原图测试实时 profile，避免重新录制。此探针默认仅准备计划，不读密钥、不调用 API，也不复制图片：

```powershell
py -3.12 -B scripts/probe_camera_live_profile.py --trial SAVED_TRIAL --output NEW_PROBE_DIRECTORY
# 取得本次单独授权后，才在同一命令后追加以下开关：
# --run --allow-cloud-vision
```

每个探针目录终身最多一次请求，估算费用预留上限 US$0.25；失败、中断或次日重启均不自动重试。未返回 usage 时保留全额预留，不能记为零费用。`probe_result.json` 保存来源帧 ID/哈希、实际配置、响应时间、usage 和结果完整性；这不是准确率测试，也不是实时视频。60 秒是网络等待设置，客户端超时不证明服务器未执行或未计费。没有独立人工标签时，不声称实时配置与 Max 等准确。

本轮本地验证：953 项 Camera 回归测试通过（模拟模型、像素、异步服务及临时文件）；包括超过 400 帧/约 80 秒模拟延迟的源帧保留、内存上限、退出顺序、预算结算及不完整响应拒绝。只准备了第 18 帧的测速计划，尚未运行新收费请求或真实摄像头测试，因此尚无 Medium 的实测响应时间或准确率结论。

新一轮素材采集可以同时比较“本地模型”与“本地模型 + AI”，两边始终使用相同原始帧。这不等于 YOLO 微调前后对比，AI 输出仍需人工核对。

```powershell
# 仅核对参数：不读画面、不调用 API
py -3.12 -B scripts/start_camera_learning_comparison.py --allow-cloud-vision --prepare-only
# 明确启用本轮云端图像复核及本地视频保存
py -3.12 -u -B scripts/start_camera_learning_comparison.py --allow-cloud-vision
```

此受控启动器现在默认实时 profile（Sol / Medium / concise），四个 30 秒动作阶段各最多选择一张完整原图；总计最多 4 次请求、估算预算 US$1、实时单次预留上限 US$0.25。显式加 `--profile offline-max` 才使用原 Max / 32768 / 600 秒配置，总预算 US$2、单次预留 US$0.50。使用当前已配置的密钥，不写入命令参数。完整原图和最多一个同帧上下文裁剪发送至 API，预算不足时拒绝发送。价格配置依据 2026-12-08 的[官方模型页](https://developers.openai.com/api/docs/models/gpt-6.2-sol)，后续手动运行前应核对价格。

受控实验可显式加 `--max-concurrent 4`，避免较慢的请求让后续动作样本在排队期间失效；总请求数、单次和总费用上限不增加。`--cost-cap-usd` 只能下调本轮预算，可在补录时扣除已知前轮费用。动作顺序为单手手机、水瓶、相机或换角度手机、放下物品操作电脑；当前阶段与倒计时始终独占底部大号黄色一行，旧源帧信息与快捷键另行显示。提示只是操作安排，不能当作图中物体的真值；用户未完成的动作必须在实验记录中保留为未验证。

### 手边物品漏检诊断与实验选帧改进（2026-12-08）

本地回放核实：当前 `yolo26m.pt` 的 80 类中没有 `camera`。保存帧 71 的小物体位置被全图推理标为 `remote`，Hand ROI 则未检出该物品；该物品没有被 ROI 裁掉，不能靠调整置信度增加权重中不存在的类别。没有修改模型权重、原始类别或历史 CSV。

受控启动器现在显式启用 `--controlled-selection best`：每阶段先 PREP 8 秒、再 HOLD 至第 22 秒；仅从第 19–22 秒内最多 6 个源帧中按清晰度、曝光及可靠手部 ROI 质量选一个有效源帧。评分不读取物体类别、物体置信度或动作提示；没有可靠手腕时回退整图画质，有效帧不足时明确跳过。仍保留旧 `first` 策略及两样本模式。慢采样实验显式使用 `--verification-track-gap 3`，以适配实测约 1 Hz 处理间隔；正常 Adaptive 默认值不变，其他外观、几何、代次和过期结果校验没有放宽。选择证据与实际源帧 ID/哈希写入 `control_schedule.json`。

AI 请求仍保留完整原图，最多附加同一张图的 1 个局部视图。新 `hand_associated_small_object_geometry_v2` 根据手部区域与物体框的相对几何关系选择局部图，包含完整候选物体及留白；不把靠近手当成手机或相机的身份证据。帧 71 的局部图由 `[31,31,287,240]` 缩为 `[128,111,187,178]`，没有改变原像素或合成细节。

新增 `raw_observed_objects` 保存 JSON 解析后、可靠性过滤前的 5 个对象字段，标记 `raw_observation_contract`、`raw_observed_coordinate_space=api_reference_image_pixels` 与原 API 参考图尺寸；这是安全有界的模型对象副本，不是完整 HTTP 响应，也不能当作已采纳框。经过过滤并映射回原图的 `observed_objects` 独立保留。审计字段不放宽分类/定位阈值。

一次真实同帧复核（仅帧 71）耗时约 34.047 秒、估算 US$0.015126，响应完整。该次模型仍未明确给出手机或相机，原始审计中的不确定对象坐标也是 null，因此不能声称改进了该目标的识别。白色设备真实类型尚待用户确认，不把动作提示当 Ground Truth。结果保存在 `verification/diagnostics/handheld_20261208T095315Z_552c7da0/`，此前两轮加此次复核累计估算 US$0.1359725，无自动重试。989 项 Camera 模拟回归通过；新 best 策略尚未再次进行真人四动作实测。

### 真人 best 复测与实时 UNKNOWN 显示修正

用户随后确认白色设备为可独立拍摄的大疆相机，已保存为 `USER_CONFIRMED: camera`。只确认了物品类别，没有确认精确框或完整场景标注；不是训练样本，也没有训练或替换权重。新结果单独保存，不改旧 AI / YOLO 预测。

`learning_comparison_20261208T115216Z_c0b7f8a020` 完成新的四阶段实测，用户确认画面正常、四动作全部完成。各阶段选中 frame 37/76/120/158，原帧时间约 21.687/49.406/81.250/110.265 秒；四次响应均完整，耗时 40.941/26.991/19.514/33.194 秒，本次估算 US$0.067070，已授权实验累计 US$0.2030425。

frame 37 的本地候选为 remote，AI 源帧注释实际返回 cell phone，uncertainty=0.25。这是明确的源帧识别结果，但约 42 秒后送达当前 frame 95 时原手机跟踪已消失，不能将该手机框移植到新画面。四次请求共 18 个原目标，仅 5 个通过当前跟踪校验；另 13 个因跟踪不再可见（9 个）或 generation 已变（4 个）而拒绝。198 条处理观测中有 60 条实际显示了已采纳的显示器、杯子或水瓶身份；相机阶段的原始 AI 对象中仍没有 camera 候选，不能据此声称整体准确率提高。

UI 原先把未审核、等待、区域证据及失效旧结果统一呈现为 UNKNOWN，容易误解成 AI 全部失败。现在 UI 分别显示 LOCAL candidate / AI pending / selecting / prior result not applied / AI uncertain；手部区域不是单个物体，不再绘制大块 UNKNOWN 类别框。最近一次 AI 源帧编号及 phone/camera 关键结果独立显示，整图旧框仍不会叠到实时新画面。已采纳标签与所有数据状态、安全检查、置信度阈值保持不变；旧录像原样保留。

本轮独立录制接收 820 帧，795 个不同接收源进入 1483 编码帧，队列丢帧为零，25 帧因固定帧率重采样舍弃。录制期间有 4 次 Windows 元数据文件原子替换拒绝访问；原错误保留，新代码对同一已写好的临时清单增加短暂有界重试（不重读相机、不重复视频帧或 API 请求），永久失败仍报告且保留旧清单。

### 录制完整性与旧帧回看（2026-12-08）

动作测试应保留默认实时视图，不加 `--reviewed-source`。AI 原图对照会单独保存；按 L 才手动回看旧源帧。自动显示旧 AI 源帧会让预览看似冻结，即使独立摄像头采集和动作倒计时仍在运行。对比预览视频忠实记录屏幕展示状态，不能代替原始接收帧录像。

新受控启动器显式使用 `--record-source-video --source-video-mode capture`：同一 `LatestFrameReader` 在替换最新帧前，将接收到的画面非阻塞地交给有界队列和独立写盘线程；不建立第二条摄像头连接。`capture_video/capture_<UTC>_<id>/capture_manifest.json` 记录接收数、排队丢帧、编码源帧、重复帧、重采样舍弃、断流、错误与关闭状态；`capture_frames.jsonl` 保存独立 capture_id、摄像头序号、UTC、原像素哈希及时间间隔。模型 CSV 中的 `config.camera_frame_sequence` 可与该序号关联；模型 sample_id 与捕获 ID 属于不同命名空间。

独立原视频位于该目录的 `media/camera_test_media_*/original.avi`，准确路径也写入 capture manifest。固定 FPS 的有损 MJPG 仍会重复/重采样；只保证报告 PC 实际接收到的画面及保存情况，不保证每个硬件帧都被接收或无损保存。队列过载会计丢帧；写盘失败与长时间断流会明确报告。默认录制仍关闭，ephemeral 禁止任何录像；传统 `sampled` 模式保持可用并保留历史文件。

实际本地验证（无 API）：`capture_validation_20261208T0934` 中摄像头接收 127 帧/约 22.265 秒，模型只处理 35 帧；队列丢帧、断流、写盘错误均为零。122 个接收源帧进入视频，5 帧因固定帧率重采样舍弃，101 个时间填充重复帧，共 223 编码帧；320×240 原视频完整解码通过。这验证录像与模型处理解耦，不是识别准确率实验。录制修复后，970 项 Camera 模拟回归测试全部通过。

本次实测的四次 Max 复核耗时 315.13–417.06 秒。只有离线 Max profile 采用 600 秒请求等待上限；实时 profile 为 60 秒。完成两分钟动作后可继续等待，开启 `--controlled-finish-when-results-ready` 后所有选中请求返回且队列排空时正常收尾。初始最大时长、实际采集经过时间和提前结束原因写入控制计划/报告。尚未完成的请求不会被当作成功。

结果存放在 `data/Camera/cameraActivityDataCollection/verification/learning/recordings/learning_comparison_<UTC>_<UUID>/`：结构化观测、`source_video/.../original.avi`（无框的采样原帧录像）、`camera_test_media/.../preview.avi`（左右对比录像）和原图/对比 PNG。原帧录像在选择 AI 复核旧帧之前取当前摄像头帧，两种视频复用同一条摄像头连接。原帧 AVI 是有损 MJPG、只包含实际处理的采样帧，可能按编码帧率重复保持；不是全部硬件帧或无损原始码流，时间与源帧哈希映射见各自 `frames.jsonl`。

启用 `--controlled-reviewed-source` 后，AI 返回时显示其实际分析的旧原帧及对应本地结果，画面明确记录源帧编号；采集和无框原帧录像仍继续。动作提示使用当前采集阶段。对比预览的定时截图在复核源图模式下可能重复同一张原图，因此后续素材选择应按像素哈希去重。预算和采样数量不因并发或等待而增加。同段录制仍属于一个采集分组，不能拆成独立训练、验证和测试数据。

若实时阶段没有等到 AI，可在**另行获得这轮图像/付费授权后**复用已保存的 1–4 张原图进行离线复核，不需要重新拍摄。下面的默认命令只准备计划，不读密钥、不调用 API：

```powershell
py -3.12 -B -m data_collection.Camera.learning_frame_recheck --trial SAVED_TRIAL --output NEW_RECHECK_DIRECTORY
# 获得新的授权后才运行；不要对失败的收费请求自动重试
py -3.12 -u -B -m data_collection.Camera.learning_frame_recheck --trial SAVED_TRIAL --output NEW_RECHECK_DIRECTORY --mode run --ai-verification openai --allow-cloud-vision
```

离线入口使用 Sol Max、32768 输出 token 和 600 秒等待上限。先处理首张，结构化结果有效才继续其余图；总计最多四次、新一轮总估算上限 US$2、每次预留 US$0.50，包含额外输入余量。缺少 usage 时保留整次预留，不能记为零费用；实际扣费需账单确认。历史请求失败不代表免费。实际运行前会读取现有 Windows 用户环境密钥，缺密钥在预留预算前停止。Mock 与真实账本分开，重启不重置授权轮次的次数与总预算，失败或缺结果不自动重试。原图、原始结果和历史录像不会被覆盖。

离线结果、同帧对比图应明确标记 `OFFLINE_SAVED_SOURCE_RECHECK_NOT_LIVE_OR_GROUND_TRUTH`。离线截图不应冒充实时录像中已经出现过的 AI 结果；如另行导出图片轮播，必须与连续现场录像区分。人工核对前不计算或宣称准确率提升。

人工边框核对窗口会保留每次修改；修改框后需要重新确认该帧完整。训练核对模式的“确认完整并下一张”会写入同一个审核时间戳再前进，右侧列表和原图同时显示对象编号。高度重叠的同类别框会提示疑似重复，供人工判断；程序不会自动删除，也不会把聊天确认代填为逐帧完成记录。

```powershell
# 只读检查当前人工框；每次生成新报告，不改原标注
py -3.12 -B -m data_collection.Camera.verification_box_audit NEW_BOX_REVIEW
# 可定位到指定原图继续核对
py -3.12 -B -m data_collection.Camera.verification_independent_review gui NEW_BOX_REVIEW --source-id B
# 仅导入合格的人工框元数据；不复制训练图片、不启动训练
py -3.12 -B -m data_collection.Camera.recognition_memory_cli --user local import-box-review NEW_BOX_REVIEW
```

数据库桥接校验原图哈希、整帧确认、每框审核与修改顺序、固定类别版本及疑似重复框。未确认或存在重复疑点的来源整帧暂缓导入。可见物品的元数据允许在保留不确定/遮挡区域证据的同时入库，但相关整图仍不能作为普通 YOLO 训练背景导出。重复导入幂等，后续修订产生新证据并停用已被替代的旧记录；不覆盖原始标注或旧模型结果。

产品层的“显示器”合并不等于修改 COCO 权重的类别 ID。实际微调导出仍需明确保留原类别或新增通用类别，并配置原类别复习数据和独立测试；不能把 laptop/tv 等 ID 直接混成一个 ID 后声称保留原模型能力。

新固定类别、人工答案和四套历史预测可以在完全相同的框、匹配规则及来源帧上重算；该变化仅是类别粒度调整，不是模型训练或定位能力提升：

```powershell
py -3.12 -B -m data_collection.Camera.verification_taxonomy_review OLD_REVIEW
```

2026-12-08 实际检查：数据去重后已知原始画面 32 张、4 个采样 session；大量 PNG 是重复导出或带标记图，不能当作独立训练样本。104 个类别答案来自其中 8 帧、1 个 session；当前完整人工核验的训练框图片为 0，故训练尚未启动、没有产生候选权重。数据库里 79 条类别答案不自动满足框验证和整图标注完整性。

为减少重复劳动，已准备好 8 帧、104 个旧人工类别的训练框核对数据。所有框仍标为待核对；用户应修正位置、删除同一物体的重复框、补漏并确认每帧完整。原类别无需重填。该预填数据只能作为训练核对，不能拿来冒充独立测试真值：

```powershell
py -3.12 -B -m data_collection.Camera.verification_taxonomy_review OLD_REVIEW --prepare-box-review --output-parent data/Camera/cameraActivityDataCollection/verification/learning/box_reviews
py -3.12 -B -m data_collection.Camera.verification_independent_review gui NEW_BOX_REVIEW
py -3.12 -B -m data_collection.Camera.recognition_training_readiness --root data/Camera
```

训练集还需要不同采集时段的完整人工框。按 session 分隔训练、验证、测试，不把同一段视频的相邻帧随机分到不同集合。已有 `RecognitionMemory.save_training_sample` / `export_training` 会检查人工类别、边框、整图完整性、样本修订及分组；未完成核对的数据保持隔离。当前不能把“已入库”写成“模型已训练”，也不为演示把原权重复制成训练后权重。

真正得到候选模型后，用新增的两模型同帧窗口采集**同一段新的视频**。左／右使用相同原图及 imgsz/conf/IoU，模型各加载一次，只有一个摄像头读取器，原始与固定类别分别记录；模型文件必须存在且哈希不同，默认不下载任何权重，不调用 AI API：

```powershell
py -3.12 -B -m data_collection.Camera.paired_yolo_comparison --baseline yolo26m.pt --candidate PATH_TO_TRAINED_BEST_PT --imgsz 640 --max-seconds 120 --record-video --snapshot-interval 10
```

`S` 手动截图，`Q` 退出。默认仅保存结构化 CSV；上例的两个显式开关另保存本地视频和截图。输出在 `data/Camera/cameraActivityDataCollection/verification/learning/paired_comparisons/` 下的新会话目录。CSV 包含每个模型的路径/权重哈希、原始类别/框、统一类别、状态、时间戳、同帧像素哈希和推理耗时。断流／推理失败分别记录，不能当作空检测。本入口只比较两套 YOLO 权重，不把额外开启 AI、Pose 或 ROI 的差异归因于训练。新视频还应独立核对真实物体和框，按同一固定类别比较 Precision、Recall、UNKNOWN 与速度；不能把旧细类分数与新粗类分数直接称为训练提升。

## 独立人工框评价

新增 `verification_independent_review.py`，复用已保存、哈希校验通过的源图，**不继承模型候选框或原来的 104 项人工类别**。旧评价文件和 47 项结果不变。只有明确运行 create 才在新的本地目录复制所选原图；不会发起 API 请求，窗口也不会自动启动。

```powershell
# OLD_REVIEW 是旧的 scene_review/review_... 文件夹；可从旧数据选择 D/E/F/G。
py -3.12 -B -m data_collection.Camera.verification_independent_review create OLD_REVIEW --source-id D --source-id E --source-id F --source-id G
# 将打印出的新目录替换 NEW_REVIEW。
py -3.12 -B -m data_collection.Camera.verification_independent_review gui NEW_REVIEW
py -3.12 -B -m data_collection.Camera.verification_independent_review evaluate NEW_REVIEW --model "Local=local_only=OLD_REVIEW" --model "AI=ai_corrected=AI_REVIEW"
```

标注时只显示原图：拖框后输入实际通用类别；允许编辑、删除及标为 occluded / uncertain。看不清不能猜成手机、相机或空区域。每帧应完成固定范围内所有可辨认物体的标注，再明确确认完成。`create --class phone --class camera` 等可预先固定类别范围；不能看过模型结果后只保留容易识别的物体。

新报告分别列出类无关的一对一定位覆盖率、已匹配物体的条件类别正确率，以及完整的类感知 Precision / Recall、FP / FN。UNKNOWN 和未检出不能算正确；条件类别分数不能代替整体检测质量。遮挡及无法判定区域单列，模型在这些区域接受的预测也会计数供复核，而不是悄悄排除后宣称准确。

有独立人工框之后，才能在同一批图上比较识别变化；没有新云端结果时，不能声称新增多视图策略提高了多少百分点。这些旧帧适合开发检查，最终验收还需独立的新场景留出集。

本评价只比较 **Object Identity Evidence**，不评价 ON_TASK/OFF_TASK 或最终行为。默认仅使用 Mock，不创建云端客户端、不读取 API Key、不上传图像。

当前运行策略优先采用明确且有效的 AI 复核答案，允许纠正 YOLO 类别；AI 自身不确定、位置匹配不清、轨迹过期或请求失败时保持 UNKNOWN。这是最终输出的决策规则，独立人工标签仍用于评价 AI 答案是否真正正确。历史实验使用当时记录的应用状态，不因当前规则变化而重新标注旧数据。

## 三种策略与评价单位

- `local_only`：仅当前本地视觉证据，证据不足时 UNKNOWN。
- `always_per_event`：每个新候选事件进行一次复核；不是每一帧调用。短时间内的同一事件有多帧时仍只有一次正常事件请求。
- `adaptive`：使用正式自适应引擎的跟踪、时序、质量、缓存、矛盾检查和预算规则。

三者按相同时间顺序回放同一批原始帧及本地检测。AI 响应是预先独立准备的 Mock 响应，不能由 Ground Truth 在运行时生成。隐藏的参考类别、物体实例 ID、人工标注信息不得传给决策引擎或 Mock provider。

评价单位是每行指定的 **一个物体/候选区域观测**。这不等同于整幅图像上所有 COCO 物体的检测 mAP；若要报告整图检测召回率，需要另建包含所有物体和真实框的完整人工标注集。连续多帧可共享 `event_id`，但每帧的 `observation_id` 必须唯一。每小时调用率使用清楚声明的真实回放时间跨度，不能把快速离线执行耗时当作真实采集时长。

参考标签必须由独立人工审核：`label_status=HUMAN_VERIFIED`、`source=human/user`，有审核人及 annotation ID。AI PSEUDO_LABEL、AI 与 YOLO 一致、同一 Track ID，都不能替代人工真值。空区域要明确标注 `no_object=true`；无法确定的人工样本应暂不进入定量评价，不能强行记为空区域。

## 统计规则

| 指标 | 定义 |
| --- | --- |
| TP | 明确输出的类别等于该候选区域的人工类别 |
| FP | 输出了错误类别，或在人工标注为空的区域输出物体 |
| FN | 人工标注有物体，但输出错误类别、未检出或 UNKNOWN；错误类别同时计 FP 和 FN |
| TN | 人工标注为空且系统明确输出 no_object；UNKNOWN 不算 TN |
| Precision / Recall | TP/(TP+FP)、TP/(TP+FN)；分母为零时保留 null |
| UNKNOWN / Abstention | 无可靠类别的观测比例，单独保留本地未检出数量 |
| Calls per Event / Hour | 实际 Mock 请求数 / 唯一事件数，以及请求数 / 采集小时数 |
| Cost / Latency | Mock 的估算费用和复核延迟；不代表真实账单或云端延迟 |
| False Cache Reuse | 被复用标签的源观测与当前人工物理实例 ID 不同；同类不同物体也算错误复用 |

缓存源帧无法关联人工实例时报告 `cache_reuse_unverifiable_count`，不能将其当成已证明安全的复用。物体实例 ID 仅用于评价，不能参与跟踪或缓存命中。

报告同时列出调用节省、Precision/Recall 变化、UNKNOWN 变化、FP/FN 变化。Adaptive 即使节省请求，若增加误检或漏检，必须直接报告质量下降。没有真实标签和真实 API 测试时，不得把合成样本结果写成真实准确率提高或实际收费节省。

默认逐观测统计会计入等待时序证据期间的 UNKNOWN/FN，保留真实的响应速度代价。报告另列每个事件最后一条观测的结果及从事件开始到首次识别的时间；不能单独挑选事件最终结果，掩盖早期拒答或延迟。离线等待 Mock 完成仅用于回放可复现，不表示摄像头循环会阻塞等待 API，也不能模拟真实网络延迟。

## 输入与输出

输入采用 `object_verification_evaluation_v1` manifest，包含 `sample_origin`、`duration_seconds`、`observations`。真实回放要求本地原始 `image_path` 和 `image_sha256`；文件哈希必须匹配。没有图像授权时可只运行合成示例，不能偷偷从历史视频抽取训练图片。

每个观测包含 `observation_id`、`event_id`、`session_id`、`frame_id`、`timestamp_seconds`、本地 `local_detection`、独立 `mock_response` 以及单独的 `ground_truth`。真实输入标签形如：

```json
{
  "object_class": "cell phone",
  "object_instance_id": "reviewed-physical-object-001",
  "label_status": "HUMAN_VERIFIED",
  "source": "human",
  "reviewer": "reviewer-local",
  "annotation_id": "review-001"
}
```

`ground_truth` 仅送入 scorer。合成示例使用 `SYNTHETIC` 和 `source=synthetic`，不会假冒人工标签。结果放在新建且被 Git 忽略的 `verification_eval_<UTC>_<UUID>/`，包含 `metrics.csv`、`predictions.csv`、`evaluation.json` 和 `report.md`。不覆盖历史 CSV。

```powershell
# 完整三策略回放；生成合成像素，使用实际自适应引擎及预定义 Mock 响应
py -3.12 data_collection/Camera/evaluate_verification.py --demo

# 真实原始帧 + 独立人工标签 + 预先准备的 Mock 响应，仍不发送网络请求
py -3.12 data_collection/Camera/evaluate_verification.py --manifest path/to/reviewed_manifest.json

# 单元测试，包括参考标签不会泄漏到策略、不同物理实例的错误复用检查
py -3.12 -B -m unittest discover -s tests -p "test_verification_evaluation.py"
```

三策略完整回放另生成 `event_final_metrics.csv`。默认输出目录为 `data/Camera/cameraActivityDataCollection/verification/evaluations/`，通过 `--output-dir` 可指定本地目录。没有真实人工标注集时，合成示例只验证逻辑链路，真实准确率与真实 API 节省量保持未验证。

## 后续批量微调：仅设计，本次不启动训练

个人 Recognition Memory、经单独授权的训练样本与通用模型权重分开管理。AI 标签先保存为 PSEUDO_LABEL；只有标签和准确 Bounding Box 被人工明确审核的样本才可导出训练集。确认物体类别不等于确认原 YOLO 框正确，二者都要审核。用户纠正和后续撤回保留审计历史；清理训练样本与清理识别记忆是独立操作。

训练前至少需要：

1. 有授权的原图、像素坐标 Bounding Box、审核类别、审核人、原始来源和采样时间。
2. 明确且版本化的类别表：原 COCO ID/名称不能静默重排；新相机类别使用新 ID。
3. 足够多样的视角、遮挡、照明、用户及环境；包含正常识别样本和代表性负例，不能只有模型出错片段。
4. 按采集时段/视频、用户和环境形成 split group。同一视频的相似帧不得随机散入训练和测试。保留独立最终测试集和原有类别回归集。
5. 合法取得的 COCO/原类别代表性回放数据，检查灾难性遗忘，而不是只训练个人桌面物体。

独立训练任务应输出候选权重、基础权重 SHA256、类别表版本、数据清单及 split hash、超参数、依赖版本和评估报告。先比较新旧模型各类别 FP/FN、UNKNOWN、原 COCO 能力、速度和内存；预先定义验收阈值，包含不得恶化的关键类别。通过人工审核后才能显式部署，保留原 YOLO26m 与上一已验证版本并支持回退。后台不得自动训练、自动换权重或跨用户汇聚个人样本。当前没有执行任何训练命令。
