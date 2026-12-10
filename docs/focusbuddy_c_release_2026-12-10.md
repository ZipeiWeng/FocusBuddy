# FocusBuddy C 交付冻结与短验收

交付候选采用固定的 YOLO26m、Pose Heavy 和动态 Hand ROI。本地识别立即提供有效结果，视觉云端复核需要授权，并沿用同一实验账本。默认英文使用已选 Warm B 英音，中文使用 C Bright。语音回答由 Faster Whisper Base 在本机转写。保持 6 秒初始静音等待，语音有效时继续收音到话语结束。实验权重的训练和替换均独立于这次验收。

[原始 YOLO26m 登记](../data/Camera/model_versions/baseline/401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7/baseline_manifest.json) · [可乐罐实测使用的 r5 冻结清单](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/release_freeze_r5.json) · [第三次现场使用的规则清单](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/release_freeze_r3.json) · [验收计划](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/plan.json)

从项目根目录检查正常启动入口的实际参数。准备检查不会启动相机、麦克风或外部服务。

```powershell
py -3.12 -X utf8 -B scripts/start_camera_live.py --camera-url msmf:1 --ai-verification local --local-voice-feedback --voice-backend whisper --voice-profile cosyvoice-native --prepare-only
```

运行本地版时去掉 `--prepare-only`。中文问答将语音参数换成 `--voice-language zh-CN --voice-profile c-bright`。正式视觉复核继续使用已获授权的研究入口与累计费用账本。

## 手机实测

这是一轮组件交付验收。A、B 展示同一帧的本地识别，C 独占自动问答。沿用 iPhone DroidCam 和经确认的 US$0.06 视觉预算，测试录像存于本机。

第一次测试累计 62.94 秒有效画面，处理 31 个同帧样本，没有采集失败。C 完成 14 次真实视觉复核，费用估算 US$0.00500，API 延迟中位数 3.27 秒。用户确认听到并回答了自动英文提问。日志记录三次自动问题和四次本地转写，其中一次是追问。已记录的两次答复均未被采纳。用户指出语音问手边物品时，黄框圈中了笔记本电脑上的鼠标。 [第一次采集摘要](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/captures/run_de544cd3e5e4/capture_summary.json) · [第一次同屏录像](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/captures/run_de544cd3e5e4/media/comparison/camera_test_media_20261210T012555Z_64d15c440b/preview.avi)

问题出在单帧提问路径将宽大的检测 ROI 覆盖当作手部关系。三次实际提问目标与计算出的手腕距离分别为 158.0、118.1 和 138.5 像素，可靠手指点也没有落在这些框内。修订版依据同帧手指投影或紧贴手腕的目标判断即时提问，单帧推断的提问明确指向黄框。收尾等待已完成的问答结果被日志消费。三次错框的几何证据重放全部被拦住，132 项本地回归通过。

第二次手机补测得到 53.17 秒有效画面和 27 个同帧样本，完成 11 次视觉复核，估算费用 US$0.00408。C 自动发问两次，四次本地转写均完成。修订后的收尾等到两条问答结果作出记录，两条均未被采纳。用户仍指出黄框圈错物品。单帧手指和背景框在二维图像上可以重叠。 [第二次采集摘要](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/captures/run_540e6fb62d86/capture_summary.json) · [第二次同屏录像](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/captures/run_540e6fb62d86/media/comparison/camera_test_media_20261210T013233Z_73f63076e9/preview.avi)

第三版对连续近手候选检查手腕和同一物品框是否一起移动。在两轮共 58 个历史同帧样本上重放，原先发问的五个帧均未产生可问候选。合成正例中同一物品跟手移动可触发，静止背景叠在手边会被拦下，133 项本地回归通过。

第三次真人验证取得 45.88 秒有效画面、25 个同帧样本和 11 次实际视觉复核，估算费用 US$0.00397。C 没有得到同时满足近手关系、连续跟踪及共同运动的可问候选，用户确认没有听到问题。三次试验共 36 次视觉请求，估算累计 US$0.01305，未结算预留为零。真机图传、云端复核和本地语音收发已有实测。正确框选及答复采纳尚未通过同一轮的真人验收。 [第三次采集摘要](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/captures/run_6e433c29d66d/capture_summary.json) · [第三次同屏录像](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/captures/run_6e433c29d66d/media/comparison/camera_test_media_20261210T013759Z_09fd365610/preview.avi)

用户确认第三轮拿的是果冻。本地 YOLO 的全画面和 Hand ROI 输出均无 `jelly` 标签。云端在相近位置给出包装物、纸盒、手持小物品或小容器等候选。现有记录不足以确认某一个候选框精准包住果冻，后续跟踪和互动判断没有给出可问目标。已补充 `jelly`、`Jell-O` 和「果冻」的本地语音解析，适用于已经绑定同一目标的明确回答。原始视觉结果、历史人工标签和权重保持原样。包括这些语义测试在内的 147 项本地回归通过。

## 云端物品命名修订

第五版命名提示要求按完整画面中可见的特征给出最具体的类别。例如果冻本体可辨时输出 `jelly`，只看见一只铝箔小袋时描述可见的包装并将内容保留为未知。「包装物」「手持小物品」一类描述仍可保留在候选字段，有可靠位置时也保留框，但这些结果不进入已确认类别或发现轨迹。已有显示器、手机、相机等项目归类继续应用。

回放第三轮既有 11 次返回的 141 条物品观测，4 条带位置的泛称改为候选，原始名称与几何仍可复核。新提示和过滤通过 258 项本地联测。

经用户授权，用同一 GPT‑6 Luna 模型和第五版提示词对第三次手机录像的第 2101 源帧做了一次离线复核。原图取自有损 AVI 的零基索引 392，记录中保留解码像素哈希。发送的是缩放至 512×384 的完整画面和目标位置提示。约 4.04 秒后返回 12 条物品观测，未给出 `jelly`。`packaged item` 降为候选，换算回 640×480 源帧后与旧 `small handheld item` 候选框的 IoU 为 0。旧框也来自模型，不能据此确定实际果冻框。本次结果未进入实时提问或训练。 [原始复核记录](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/offline_rechecks/jelly_2101_specific_names_v5/result.json)

本次使用 1,337 个输入和 403 个输出 Token，按项目配置费率估算 US$0.0003352。原 US$0.02 单次预留已按用量结算，本地累计 37 次请求、估算 US$0.0133872，US$0.06 总上限内剩余 US$0.0466128，未结算预留为零。 [用量及本地账本记录](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/offline_rechecks/jelly_2101_specific_names_v5/usage_accounting.json)

### 同帧局部细节对照

沿用第 2101 帧、GPT‑6 Luna 和第五版识别提示。新请求的整图 PNG 与上次哈希一致，附加视图是从 640×480 源帧直接截出的 61×144 像素手边区域，未放大。区域以旧候选框加留白选取，旧框没有人工位置标注。每种输入只得到一次云端结果。 [同帧对照原始记录](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/offline_rechecks/jelly_2101_full_plus_target_v5/result.json)

| 输入 | 云端命名 | 定位 | 耗时 |
| --- | --- | --- | ---: |
| 完整画面 | `packaged item`，包装物 | 有候选框，与旧候选框不重叠 | 4.04 秒 |
| 完整画面加手边局部 | `foil sachet`，铝箔小袋，内容不明 | 未返回小袋的定位框 | 4.81 秒 |

两次结果均未给出果冻类别。补充局部让包装描述更具体，但这条无框观测不足以绑定提问对象。此次新增一个请求，1,501 个输入和 437 个输出 Token，估算 US$0.0003686。账本累计 38 次请求、估算 US$0.0137558，余 US$0.0462442，未结算预留为零。现有正式配置和实时验收结果保持原样。

### 第四次真人短验收

参与者按 Enter 后，用手机 DroidCam 录得 45.09 秒有效画面、48 个同帧样本，录制阶段没有摄像头读取失败。同屏录像和原始录像均已保存在本机。C 完成 11 次真实视觉复核，估算 US$0.0037772。US$0.06 账本累计 49 次请求，估算 US$0.017533，余 US$0.042467，未结算预留为零。 [第四次采集摘要](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/captures/run_424e3b8a99cc/capture_summary.json) · [第四次同屏录像](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/captures/run_424e3b8a99cc/media/comparison/camera_test_media_20261210T020712Z_0a7b54c61c/preview.avi)

48 个样本中，常规 Hand ROI 只在 1 个样本从可靠左腕生成；右腕没有通过可靠性判断。问答诊断还可以参考较粗的手部关键点，因此其帧级结果分为 15 个没有当前可靠手部证据、33 个背景或缺少足够的手物关联。逐目标诊断中有少量候选进入时间证据或共同运动等待，最终通过提问筛选的目标为零。共记录零次自动提问、零次答复采纳。本轮确认了真人启动后的图传及云端链路，黄框指向、提问和答复采纳的真人闭环仍待验证。

### 正式问答前的本地机位校准

使用同一手机输入、冻结的 YOLO26m、Pose Heavy 和 Hand ROI，以 `ephemeral` 模式检查手部输入。218 个样本里有 81 个生成手部 ROI。右手最长连续 20 个样本，左手最长连续 4 个样本。统计覆盖调整机位和试举物品的全过程，连续样本表示手部区域仍可用，实际持有物与物品框的对应关系另需目视核对。未保存图像、录像或逐帧记录，也未使用云端复核或问答。这组数据用于准备下一次验收，不能作为问答通过结果。

用户确认手里拿的是一罐可乐。本地预览的检测框圈住了手中物品，但类别标签错误。这一条人工反馈确认了本地预览中的物品位置与命名是两个不同结果。后续可在相同机位用同一物品核对 C 能否采用与可乐罐等价的类别名称。云端若明确识别，可直接采用对应类别，低置信条件下的问答则须分别核对提问框所指、英文回答及答复采纳记录。

### 可乐罐正式短验收

第五次手机实验录得 45.64 秒有效画面，处理 36 个同帧样本，摄像头读取失败为零。9 次真实视觉复核中，7 次返回带框的 `can`、`aluminum drink can` 或 `beverage can`，模型给出的不确定度为 0.08–0.14。A 和 C 的当前有效输出均没有采纳罐类标签。没有自动提问或已采纳答复。 [采集摘要](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/captures/run_efad3a9ba82c/capture_summary.json) · [同屏录像](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/captures/run_efad3a9ba82c/media/comparison/camera_test_media_20261210T021929Z_d3e9120943/preview.avi)

例如第 622 帧的云端罐框与本地 `remote control` 检测框的 IoU 为 0.733。该条被判定为本地已存在对象，没有进入新对象追踪。日志显示，另有罐类候选因光流或变换不可靠退出，或遇到已有追踪目标占满候选容量。后段两条已匹配原始目标的罐类结果返回时，没有通过对当前轨迹的有效性检查。其中一条在第 1376 帧匹配了本地 `cell phone` 框，2.65 秒后返回时，原轨迹已消失，附近有一条新轨迹；仍需新的连续性证据才能把结果挂到新轨迹上。本轮的瓶颈是把已经有框的罐类标签安全地关联到实时物品框。 [逐帧原始及复核输出](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/captures/run_efad3a9ba82c/raw_observations.jsonl)

用本机保存的 10 FPS 原始录像对这两条延迟结果做光流重放。第一条使用最接近源帧和返回帧的已编码画面（1375、1497），通过现有光流规则，预测框与返回时的新本地框 IoU 为 0.930。第二条使用对应的已编码帧（1534、1645），因仿射变换不可靠依然拒绝。该试验使用有损录像和更密集的图像序列，说明第一条存在可复核的连续性证据，未改变正式试验的实时输出。

本轮估算 US$0.0031991。单次预留与进行中的预留曾临时阻止新增请求，既有请求结算后自动恢复。本地总账本累计 58 次请求，估算 US$0.0207321，US$0.06 上限内余额 US$0.0392679，未结算预留为零。

### 可乐罐关联修复与离线重放

关联器为已验证来源的纠错候选保留一个处理名额，并优先使用已有的当前帧补算时间验证这类候选。可靠的整图云端框若匹配唯一低置信本地检测、类别不同且尚未被原请求的物体轨迹认领，可以进入原有连续性验证。纠错要发布到当前画面，仍需要光流、外观、同场景来源以及一个可验证的当前本地轨迹。原始 YOLO 检测与历史实测记录保持原样。

使用原录像和已保存的云端回复按原顺序重放 36 个同帧样本和 9 次结果返回。旧实测的罐类有效输出为 0 帧。重放只在下一采样消费工作线程结果时，修订版在第 1534 帧把 `aluminum drink can` 关联到本地误标为 `cell phone` 的同一目标。第 1567 帧的光流证据失效后停止沿用。单独测试第 1376→1499 帧的结果时，补算框与本地当前框的 IoU 为 0.907。另有两条重点候选分别因没有唯一当前轨迹、光流证据不足而拒绝发布。重放从有损录像取最接近的已编码帧，重建像素哈希并用确定性的执行器复现关联，不能作为真人实时延迟或答复已采纳的证据。 [本地重放脚本](../tmp/replay_coke_release_binding.py)

```powershell
py -3.12 -X utf8 -B tmp/replay_coke_release_binding.py --all --next-sample
```

229 项 Camera 联合回归通过，重放费用为零。修复候选单独登记了 30 个运行文件与模型权重的哈希。仍需真人验收其在实时画面上的类别采纳，以及低置信情形的正确发问和答复采纳。 [r6 离线修复候选清单](../data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/ai_value_f6c6449198464b90/release_candidate_reassociation_r6.json)

## 验收边界

这次核对的环节包括手机图传、C 的云端返回、自动英文问句、黄框与对象一致、本地转写，以及有来源的答复采纳。物体类别的评分见独立的[实验结果索引](focusbuddy_results_index_2026-12-09.md)。四源任务相关性另行验证。
