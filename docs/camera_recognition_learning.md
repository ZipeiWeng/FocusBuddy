# Camera 识别记忆与增强分支

这次增加的是 **AI 新物体发现、候选标注入库和用户纠正接口**。数据库记录不会直接训练 YOLO、修改权重或提高模型的已测准确率；目前也没有后台训练任务。

## 逐轮训练后的对照规则（2026-12-09）

截至本轮人工核对结束，尚未训练出 V1/V2：正式左右画面仍共用同一份冻结 YOLO26m，右侧叠加 AI 证据。录制第二、第三次不会自动成为“训练第二、第三轮”，API 模型也不会因为收到本项目的纠正而自动更新。现有成绩只评价当时实际运行的本地＋AI 流程。

后续训练实验采用以下版本关系；这是待完成的训练协议，不表示权重已经存在：

| 轮次 | 始终不变的对照 | 待验证的改进方案 |
| --- | --- | --- |
| 训练前 | V0 原始 YOLO＋相同 Hand ROI，无 AI、无个人记忆 | V0＋相同 Hand ROI＋AI |
| 第一次训练后 | 同一份 V0＋相同 Hand ROI | 使用第一批合格训练标注得到的 V1＋相同 Hand ROI＋AI |
| 第二次训练后 | 同一份 V0＋相同 Hand ROI | 使用累计合格训练标注得到的 V2＋相同 Hand ROI＋AI |

每一轮在完全相同的摄像头源帧上运行两侧；Pose 与 ROI 几何共用，检测参数、类别映射、AI 配置和计分规则保持固定。另记录该轮 V1/V2 **不加 AI** 的输出，以区分本地训练的贡献与当次 API 复核的贡献。原版 V0 始终不读取增强侧的标签、记忆或训练数据。

训练样本必须具有原始图像、真实类别及已核对的物体边框，且检查整幅标注的遗漏。不把未验证 AI 伪标签自动升为训练真值。新快速核对的 ✓/✗ 仅确认类别，保存为 `bbox_verified=false`；它既不确认框准确，也不会自动补出漏检物体的训练框。不能仅凭这 78 个答案宣称已经能直接训练检测器。

按采集时段和实际环境分组留出验证及测试数据，不把相邻视频帧随机散入训练/测试两端。已用于调整规则、查看成绩或训练的帧不作最终独立验收；后续还需未参与训练的环境与物品。为比较 V0/V1/V2，可保留同一份严格留出的测试集，并在新环境独立复测。记录训练数据版本、父权重与候选权重哈希、训练参数及每轮全部成绩；训练只写独立候选目录，不覆盖 V0 或历史报告。

分别报告名称正确率、类别覆盖率、误认、漏认、不确定比例和处理延迟。训练可能退步，不要求把数字修成逐轮上升；验证未改善的候选不自动替换当前版本。当前 `paired_yolo_comparison` 已能对不同权重做同帧全画面对照，但尚未具备上述完整的双权重＋共享 Hand ROI＋AI 训练对照链路，不能将它或现有单权重 API 对照当作已经完成本协议。

## 本地训练流程试验入口（2026-12-09）

新增的入口可实际训练独立候选权重，默认仍只准备计划。它不启动后台自动训练，也不自动替换正式模型。首次小规模试验先复用已授权的本地原图与人工名称，核对训练框后再导出；类别对错答案本身不会自动升级为训练框。

1. `verification_training_from_quick.prepare_training_review` 把已完成的类别核对复制为新的 `training_box_review`，保留原始来源和哈希。已确认名称被预填，所有框保持未审核；判错但未填真实名称的区域仍待处理。旧原图、答案和报告不变。
2. 用 `verification_independent_review gui` 检查位置、删重和补漏，逐帧明确确认。无框、待定、真实无法判断的区域仍阻止该帧进入普通 YOLO 训练，不用假坐标或强行标为可见。
3. `camera_reviewed_training_export.export_reviewed_dataset` 只接收完整人工框与明确的本地训练图像授权，固定采集会话的 train/val/test 分组，检查同图或同会话泄漏。原 COCO 80 类 ID 不重编号，新类别追加；明确的用户别名仅用于新导出，历史名称保留。
4. `scripts/train_camera_candidate.py` 校验全部图像、标签、类别表和冻结 V0 的哈希；默认只创建独立计划，只有 `--execute-training` 才执行本地训练。训练快照、输出权重和日志都在新的候选目录，网络访问与自动下载关闭，训练失败不会注册成功模型。

核对窗口：

```powershell
py -3.12 -m data_collection.Camera.verification_independent_review gui "训练框核对目录"
```

已导出合格数据后，先准备计划：

```powershell
py -3.12 scripts/train_camera_candidate.py --baseline-manifest "冻结V0的baseline_manifest.json" --dataset "新导出目录/dataset.yaml" --pilot --epochs 3 --imgsz 320 --batch 1 --threads 4
```

在同样命令末尾显式增加 `--execute-training` 才实际开始。CPU、`workers=0`、关闭 AMP 等参数由本地入口明确设置。训练调用和检测数据格式参考 [Ultralytics 训练接口](https://docs.ultralytics.com/modes/train) 与 [检测数据格式](https://docs.ultralytics.com/datasets/detect)。

成功后新增 `data/Camera/model_versions/candidates/candidate_<UTC>_<UUID>/candidate_manifest.json` 和 `fit/weights/best.pt`；该文件必须真实存在、哈希不同于 V0、类别表与数据一致，才能登记为训练完成。只准备目录或导出数据都不能称 V1 已训练。

首次流程试验的数据量很小，且旧图已参与展示或历史评价，因此使用 `--pilot`，不作为未见环境准确率验收。增加类别可能使分类输出层重新初始化，保留原 80 类 ID 不等于保证原能力；需要更多代表性训练数据、原类别回放数据和独立验证。当前仍未完成完整的“不同权重＋同一 Hand ROI＋实时 AI”验收，不把已有全画面双权重工具说成该完整链路。

实现阶段的桥接、数据导出、训练入口及相关原流程联合 **64 项离线测试通过**，使用合成图像与模拟训练模型。随后完成的首次真实训练与测试见下节；自动训练仍未启用。

### 首次真实训练与同帧开发测试

2026-12-09 用户要求实际测试，并明确将以前的人工标注一起用于训练。按原图像素哈希去重，有 28 张完整人工框资料；其中 6 张符合当前普通 YOLO 完整标注导出要求，其余 22 张含未确定区域等问题。新核对的 4 张均确认完整，但保留了 10 个不确定区域，因此原样保留，没有把不确定区域当作空背景，也没有强行改成可见物品。

合格的 6 张历史图按整个采集会话分成 train=3、val=1、test=2，会话与原图哈希均没有交叉。它们都已参与过展示或开发评价，属于小规模开发试验，不能声称独立环境泛化。用户确认的 `mirro → mirror` 只应用于新导出，原标注不变。原 COCO 80 类 ID 保留，加入 11 类，总共 91 类；该合格子集没有相机或扬声器训练框。

真实训练使用 CPU、320 输入、batch=1、3 epochs，约 15 秒完成并保存独立候选：

```text
data/Camera/model_versions/candidates/candidate_20261209T080239Z_bf8a005823/
  training_plan.json
  candidate_manifest.json
  training_audit.json
  fit/weights/best.pt
  fit/weights/last.pt
```

冻结 V0 SHA256 为 `401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7`，V1 best.pt 为 `adfa19dc0830370bac6a4317a31d7763265f8c5a6bc905e9aafe7c26f282f844`。共同同形状参数中 117 组发生实际数值变化；V0 与原始文件哈希不变。安装版本实际重映射保留了原80类的分类行，不能据此推断原类别识别能力必然保持。V1 未自动部署。

实际在上述 2 张 test 图上运行了 V0/V1 同帧检测：使用同一组 V0 人物框、一次 Pose Heavy、安全人物裁剪、可靠性过滤和相同手部 ROI，两侧阈值与输入参数一致。全部 full-frame 与 ROI 原始输出独立保留；没有 AI/API、摄像头或新录制视频。

两者按每帧类别集合均为 TP=6、FP=7、FN=13，Precision=46.15%、Recall=31.58%、F1=37.50%，没有观察到识别提升。该口径与此前 8 张逐候选勾叉不同，不可把这两个百分比直接比较，也不能将此结果解释为 V1＋AI 的成绩。数据很少且已暴露，不能宣称达到 80% 或具有跨环境提升。

独立结果与标为 NOT LIVE 的同帧图片：

```text
data/Camera/comparison_exports/trained_candidates/
  candidate_evaluation_2026-12-09T081113_027Z_9b416436/
    report_zh.md
    summary.json
    same_frame_predictions.csv
    images/
```

实时本地对照支持显式开启共享 Hand ROI（仍无 AI），默认原全画面对照保持不变：

```powershell
py -3.12 -m data_collection.Camera.paired_yolo_comparison --baseline "冻结V0.pt" --candidate "独立V1.pt" --camera-url msmf:1 --shared-hand-roi --record-video --snapshot-interval 10 --scale .75
```

上述实时命令尚未运行；本次只完成保存原图上的真实推理。新共享 ROI 工具及相关回归测试通过，合成测试与真实训练/推理记录分开保留。没有新增收费 API 请求、修改其他采集模块或提交 Git。

## 本地检测与 AI 补漏

本地 YOLO26m、Pose 和 Hand ROI 保留原始输出。AI 在获得云端授权后读取完整原图，必要时附带同源上下文裁剪；它可以给出 `speaker`、`circuit board` 等原 COCO 类别之外的物体名称。显示器、手机、相机等继续沿用已有固定类别映射。

`live-scene` 是显式可选的实验配置：完整画面加最多两个上下文视图，采用 `target_and_scene` 策略。它与默认 `live` 的请求预留费用不同，不会自动启用或增加既有预算，也不代表已经证明准确率提高。

AI 返回的是历史请求源帧的证据。新物体必须通过来源身份、连续画面、纹理/外观与几何检查，才能作为当前物体显示；不能把过去画面中的框直接贴到当前画面上。当前 MVP 主要适用于有纹理、静止或缓慢移动的物体，快速移动、遮挡、替换、镜头变化及历史帧不足时可能只保留源帧证据。跟踪失效不等于物体不存在。

左右比较使用相同实体几何：YOLO 完全漏检的 AI 新物体，在本地基线中只有空的对齐槽，不会伪造成一个本地检测，也不计作基线 FP。增强侧保留实际 AI 模型、原始请求和当前跟踪验证信息。没有独立人工标注时，不能计算或宣称准确率提升。

## 识别记忆保存什么

运行时有独立、只写入的候选库，通常位于：

```text
<verification_dir>/ai_discovery_memory/
  users/<verification_user>/recognition_memory.sqlite3
```

该库使用现有 `RecognitionMemory`，不会被原始 YOLO 基线读取。与普通推理记忆的开关及目录分离，避免比较前后相互污染。

候选记录包含源 session/frame/sample、UTC 时间、原图像素哈希、request_id、AI 模型、类别建议、不确定度和原图坐标。每个请求、源框及类别采用持久幂等键，重复到达或重启重放不会重复建记录，也不会覆盖已经做过的用户纠正。

所有 AI 新记录均为 `PSEUDO_LABEL`，不是人工 Ground Truth。被遮挡、不确定或没有框的候选也可保留：无框时写 `UNLOCALIZED` 和 `null`，不编造坐标；没有明确本地匹配证据时写 `UNKNOWN_LOCAL_MATCH_STATUS`，不把“没提供证据”解释成“YOLO 没检测到”。已明确由本地框覆盖的物体默认不作为新发现重复入库；开启语音反馈后，其中有名称且 AI 不确定度 ≥0.30 的候选也会单独保留，供用户核对，不自动采用。

写入由单个后台线程处理，队列、条数及元数据字节量均有上限；失败会记录状态，不无限重试，不阻塞摄像头等待数据库。关闭时可查看 `flushed`、`close_complete` 和 `active_write`，不能把达到关闭等待上限误说成全部落盘。`ephemeral` 或禁用状态不建库、不写行为历史。

此通路不保存图像、音频、API Key 或图像数据 URL，也不会自动把实验录像/截图复制成训练图片。正常采集默认不录原视频；专用对比启动器仍按既有实验设置保存原图录像、对照录像和定时截图，这与“授权保存训练样本”是两件事。

## 冻结基线与运行配置

对比启动器在实际开始前会复制原始 YOLO 权重到独立的哈希版本目录，验证哈希，并将 `args.model` 指向该副本：

```text
data/Camera/model_versions/baseline/<sha256>/<model_name>.pt
```

运行目录内的 `model_isolation.json` 记录冻结模型和隔离策略。本地基线不使用 AI、候选数据库或新训练数据；增强侧以同一份本地模型结果为基础叠加独立证据。已有冻结版本可通过 `--baseline-manifest` 选择，哈希变化时拒绝启动。`--prepare-only` 不复制权重、不打开摄像头、不调用 API；若提供现有 manifest，只读取并验证它。

先查看配置，不发生收费请求：

```powershell
py scripts/start_camera_learning_comparison.py --allow-cloud-vision --prepare-only --profile live-scene --cost-cap-usd .50
```

实际云端运行需要移除 `--prepare-only`，并明确选择已授权的费用上限；代码仍受总次数、单次预留及总费用限制，预算不足的机会会跳过。不要因为选择了新视图配置而忽略预算。

只检查本地/Mock 通路，可使用：

```powershell
py scripts/start_camera_live.py --ai-verification mock --profile live-scene --max-seconds 30
```

Mock 不发送图片，但也不能用于证明真实 AI 的识别效果。

## 查看与纠正候选

`MEMORY_ROOT` 指上述 `ai_discovery_memory` 目录，不是 SQLite 文件本身。

```powershell
py -m data_collection.Camera.recognition_memory_cli --root "MEMORY_ROOT" list --status PSEUDO_LABEL
py -m data_collection.Camera.recognition_memory_cli --root "MEMORY_ROOT" show RECORD_ID
```

本地语音反馈支持实时预览和独立 CLI，默认都不开麦克风。实时预览可显式添加 `--local-voice-feedback`，例如先只检查配置：

```powershell
py -3.12 -B scripts/start_camera_live.py --ai-verification mock --local-voice-feedback --prepare-only
```

真实云端采集的启动命令如下。运行它会发送选中的摄像头原图并产生 API 费用，还会按需使用本地麦克风；本次开发没有执行这条命令：

```powershell
py -3.12 -B scripts/start_camera_live.py --ai-verification openai --allow-cloud-vision --local-voice-feedback
```

主预览保持实时。AI 低置信候选入库后，还须通过下述当前交互门槛。程序从已有 RAM 源帧缓冲中寻找完全对应的原图，在独立的 `FocusBuddy - Voice feedback source` 窗口只高亮一个目标，先简短询问“那是扬声器吗？”／“Is that a speaker?”。只有用户追问“哪个？”／“Which one?”才补充描述。数据库准备与语音收听都在后台完成，不等待摄像头线程。源帧、哈希、框、当前目标和提问编号匹配且 UI 确认显示后，才允许发声；背景、源图被淘汰、没有可核对的框或候选名称时不自动问。关闭卡片也会取消确认。

原有可靠性过滤仍会清空不确定结果的正式坐标。若独立原始审计中存在同源、同索引、类别建议和不确定度一致且合法的模型候选框，只将它保存为 `review_bbox_xyxy` / `UNVERIFIED_MODEL_PROPOSAL`，用于源图核对卡片。它不会回填 `source_bbox_xyxy` 或 `target_bbox_xyxy`，也不能用于实时传播或证明边框正确；用户回答“是”后仍须单独检查训练框。

AI 不确定度是模型自报信息，0.30 的询问门槛不是经校准的“70%真实准确率”。当前一次最多等约 12 秒本地语音，不清楚、低识别置信或超时均保留未确认；每次运行的询问队列和去重集合有上限。

独立 CLI 适合核对某条选定记录。先查看该记录对应的原始源帧和框，确保回答的是被选记录，而不是此刻摄像头中另一个相似物体。下面第一条只显示待确认的问题，不打开麦克风：

```powershell
py -m data_collection.Camera.recognition_voice_feedback --memory-root "MEMORY_ROOT" --record-id RECORD_ID
py -m data_collection.Camera.recognition_voice_feedback --memory-root "MEMORY_ROOT" --record-id RECORD_ID --text-answer "不是，是电路板"
py -m data_collection.Camera.recognition_voice_feedback --memory-root "MEMORY_ROOT" --record-id RECORD_ID --enable-local-voice --timeout-seconds 12
```

当前 CLI 面向具有明确源框或仅供核对的候选框、以及低置信 AI 名称的记录。完全没有可核对框的候选保留在库中，不能据此直接询问“当前框里这个是什么”。提问声线读取 `voice_profile.json`，当前中文选用 C Bright，英文选用 CosyVoice 官方样音参考缓存；Windows SAPI 继续负责本地回答识别，也可用 `--voice-profile system` 显式选择原系统播报。`--voice-language` 选择对话语言，默认声线随该语言配置，显式 `--voice-profile` 优先。默认不启麦克风，不保存用户回答录音，不调用语音云 API。

明确回答“是”只确认类别；“不是，是……”可以纠正类别。超时、含糊回答、取消或记录版本已经变化时不会悄悄确认。问题与 record_id、源身份、修订号及证据指纹关联，防止旧回答改到新物体。确认后为 `USER_CONFIRMED`，仍不代表边框或整幅标注已经人工审核。

## 后续训练的门槛

入库、确认类别、授权云端分析、保存实验视频，均不会自动触发训练。训练样本还需要单独明确授权保存图像、人工确认类别与边框、核对原图哈希并完成图中其他物体的标注。未验证伪标签、无框候选及不完整标注不能直接作为可导出的训练样本。

未来候选模型应在独立目录训练，保留 COCO 类别能力，按采集时段/环境/用户划分独立验证与测试组，避免同段视频连续帧泄漏。只有新旧模型误检、漏检、未知率和速度评估达标后才考虑部署；冻结基线及历史数据继续保留。本次没有训练或部署新权重。

相关本地回归测试：

```powershell
py -3.12 -B -m unittest tests.test_ai_scene_discovery tests.test_ai_discovery_predictions tests.test_ai_discovery_memory tests.test_ai_discovery_runtime tests.test_recognition_voice_feedback tests.test_recognition_voice_preview tests.test_camera_learning_baseline_launcher tests.test_camera_model_versions
```

这些测试使用合成图像、Mock 和临时 SQLite/小型权重字节，不等于真实摄像头补漏、真实云端准确率或麦克风效果已经完成验证。

## 本次实现及验证（2026-12-08）

- 新增 `ai_scene_discovery.py`、`ai_discovery_attachment.py`：独立新物体及当前帧证据合并。
- 新增 `ai_discovery_memory.py`：后台候选元数据入库；关闭采集后才完成的 AI 答案也可按源帧补录，不能反写已显示帧。
- 新增 `recognition_voice_feedback.py`、`recognition_voice_preview.py`：本地语音、两阶段显示确认、回答审计和源图卡片。
- 新增 `camera_model_versions.py`：冻结基线副本及独立增强工作目录。
- 接线修改 `verification_runtime.py`、`live_yolo.py`、两个 Camera 启动脚本；扩展现有 `recognition_memory.py` 的幂等导入及原子修订检查。上下文视图配置分别在原 provider/engine/profile 中扩展。
- Camera 相关完整回归 **1169 项通过**；之后新增的关闭补录场景及相关 **38 项定向回归通过**。启动器 `--prepare-only` 已验证，不打开设备、不调用 API。
- 已真实加载冻结的 YOLO26m 副本，核对 80 个原有类别及 SHA256；未运行视觉推理或训练。原始权重未修改。
- 初版代码阶段没有云端请求或真实语音测试；随后经用户授权进行了下述短回答测试。新物体的真实 Camera 联动效果仍需另行验证；没有训练、部署、commit 或 push。

## 可选的低费用云端中英文转写

为了改善本地中文转写，新增 `voice_audio_capture.py`、`voice_transcription_client.py` 和 `recognition_cloud_voice.py`。提问继续用免费的本地 TTS。当前云端语音通路先准备同一个有硬时限的录音子进程与输入设备，完成背景校准后丢弃播报期间的样本；播报结束发送 START，直接收取回答，不再冷启动录音进程、不再等待提示音或重新校准。PortAudio 时间戳门控剔除 START 前样本；仍可能有物理声卡缓冲延迟，不承诺零延迟。

约3秒未检测到回答，就提醒一次“你说话了吗？我刚才问的是：那是……吗？”／“Did you say something? I was asking: Is that a …?”，并再收听一次。重述物品问题是为了避免把“我说话了”的肯定误当作物品标签确认。第二次仍无回答则停止，保持未确认；预算不足、API错误、已经转写但意思不清楚不会被当作静音反复重试。静音不发送转写请求。最多一次静音提醒加一次用户主动要求的方位澄清，整段最多三轮，仍受本地30秒／云端60秒绝对时限约束。

“等待3秒”是最多等用户开口的时间，不是固定延迟；用户立即说话就立即开始采集。上传音频最多5秒；录音及 WAV 编码只在 RAM 中处理，不持久保存音频。不持续监听，不调用收费聊天模型或云端 TTS。默认不开麦，原冷启动 `capture_bounded` 接口继续保留兼容。

转写使用 `gpt-transcribe`，提供固定的中文/英文语言提示及通用物品名称词表。词表对所有请求相同，不含当前画面、当前候选类别或当前提问，原始转写不做谐音替换。中文和英文回答均可由同一云端转写通路处理；`--voice-language` 此时只控制提问播报语言。

官方配置价格为约 US$0.0045/分钟；5秒音频按长度估算约 US$0.000375，服务端可能按返回的计费时长结算。本地预算默认且最高 **US$0.01/滚动24小时**，每小时最多10次、24小时最多20次，并发1。请求前先预留 US$0.001；缺少可信 usage 或请求失败时保留预留。重启不清零，不能通过提高启动参数悄悄抬高已持久化的限制。该上限只管理语音，视觉 API 继续使用独立的既有预算。

预算账本固定为 `data/Camera/cameraActivityDataCollection/verification/cloud_audio/audio_budget.sqlite3`，只保存调用与用量元数据，不存录音、转写正文或密钥。用户确认的回答正文会按既有规则保存到识别记忆的修订审计中。云端处理需要显式的 `--allow-cloud-audio`，与上传摄像头图像的授权分别控制；默认关闭。

先检查语音云端配置，不开摄像头、不启麦、不发请求：

```powershell
py -3.12 -B scripts/start_camera_live.py --ai-verification mock --local-voice-feedback --voice-backend openai --allow-cloud-audio --voice-language zh-CN --prepare-only
```

真实 Camera 视觉 AI 加云端语音启动命令（会产生视觉和语音两类 API 费用，本轮没有启动它）：

```powershell
py -3.12 -B scripts/start_camera_live.py --ai-verification openai --allow-cloud-vision --local-voice-feedback --voice-backend openai --allow-cloud-audio --voice-language zh-CN
```

独立选定记录的问答可使用原 CLI：

```powershell
py -3.12 -B -m data_collection.Camera.recognition_voice_feedback --memory-root "MEMORY_ROOT" --record-id RECORD_ID --enable-local-voice --voice-backend openai --allow-cloud-audio --voice-language zh-CN
```

云端没有提供标量转写置信度，记录保持 `confidence=null`，不会伪造为100%。只对有本地声学活动、合法来源合同及明确中英文语言结果的短回答使用独立的字面确认规则；含糊、多选、否定类别、语言不明、过期或修订冲突时不确认。现有本地 SAPI 的0.75门槛保持不变。`USER_CONFIRMED` 仍只是经转写解释的用户类别回答，不等于训练边框或人工真值。

本机已安装 `sounddevice==0.5.6` 与 `requests==2.34.2`，已记录在 Camera requirements 中，本轮未额外安装软件。

### 真实测试结果

2026-12-08 使用隔离的合成物体测试记录验证真实麦克风和数据库流程，未打开摄像头：

- 旧本地识别把一次中文纠正听错且置信度约0.072，确认被拒绝，没有错误入库。
- 云端首次把“是扬声器”转写为“夕阳生气”，字面规则拒绝，保留 `PSEUDO_LABEL`；费用估算 US$0.00015。
- 加入通用词表、延长开始回答等待后，真实转写为“是扬声器。”，约1.56秒返回；测试数据库中类别为 `speaker`、状态 `USER_CONFIRMED`、修订号2，边框仍未审核；费用估算 US$0.00015。
- 两次实际云端请求合计估算 US$0.0003；未捕获有效回答的尝试没有发请求。音频未保存，测试记录带 `test_only`，未训练或替换 YOLO。
- 真实英文麦克风、嘈杂环境和真实 Camera 自动询问尚未验证；不能将单条中文成功解释为普遍识别准确率。

成功测试详情：`data/Camera/voice_feedback_tests/cloud_voice_20261208T162653Z_b17c5c7e/result.json`。

参考：[语音转写指南](https://developers.openai.com/api/docs/guides/speech-to-text)、[模型与价格](https://developers.openai.com/api/docs/models/gpt-transcribe)。

## 自动提问只针对当前疑似交互物品

新增 `voice_interaction_gate.py`、`voice_question_templates.py`。自动提问现在同时要求：

1. AI 对该具体物品仍不确定，且该条记录尚未获得用户确认。
2. 当前物体几何来源经过验证，原始请求、源帧、sample、像素哈希及源框可以精确关联；只有旧源图证据不足以证明当前仍在交互。
3. 当前同帧 Pose 与 Hand ROI 中存在可靠腕点，物体足够靠近腕点且位于手部局部区域内。
4. 至少两次不同采样、间隔不少于0.30秒，存在重复接触投影或手腕与物体共同移动。宽泛 ROI 重叠、静止邻近和单帧靠近不会直接触发。

背景物品仍作为未确认观测保存。手腕遮挡、当前 Pose 未运行、来源过期、身份换代、断流或关系不明时不新发问；头部朝向或“可能位于视线范围内”不会被当作明确使用证据。更广泛的任务相关性仍留给未来多源融合，本模块不输出 Activity 或 ON_TASK 判断。

用于提问的轨迹独立输出为 `question_targets`，始终标记 `question_only / UNRESOLVED / adopted=false`，不会进入原始 YOLO 检测或有效识别结果。当前实现只从唯一匹配的原始本地检测框传播几何；未审核的 AI review 框只用于关联，不会变成已验证检测框。完全没有可靠本地几何的 AI 新候选暂不自动询问，保留待人工复核。

首问统一为“那是……吗？”／“Is that a …?”，不先讲位置、帧号或置信度。追问“哪个？”／“Which one?”后，才按可用证据补充：“我指你手边那个，是……吗？”／“I mean the one beside your hand. Is that a …?”。只有明确持握或使用证据才说“你拿着的那个”或“你正在用的那个”；当前手部近邻门槛本身不能证明持握或使用。

可选的“电脑／屏幕左边或右边”说明来自已有本地检测几何：原始源图与当前图各只有一个置信度至少0.70的电脑／屏幕框，目标在两次画面都与它水平分离至少2像素且方向一致，才使用这类描述。多屏、遮挡、不明位置、推理未运行或来源不符时不猜方位。描述指向源图卡片中的物品；缺少更明确关系时可说明黄色框内物品。该计算没有增加视觉模型或 API 请求。

中英文使用同一个有界状态机。用户反问不会更改数据库、确认类别或触发训练。最多补充一次；第二次仍问“哪个”、低质量、取消或目标失效则保留未确认。无回答时可再提醒一次，仍不更改目标或标签。每次补充或提醒前后都重新验证同一源图和当前目标，沿用同一提问编号与记录修订。最终明确确认／纠正后才写类别和回答审计，框与训练授权仍不改变。每轮收听有原有超时，整段对话最多本地30秒／云端60秒，不会持续监听。

设置 `--voice-language zh-CN` 播报中文，`--voice-language en-US` 播报英文。本地 SAPI 使用相应已安装语言的语音与识别引擎；可选云端短回答转写同时接受中文和英文。只有用户主动反问才可能多一次短音频转写，仍受原有次数和费用硬上限管理；补充问句由本地模板与本地 TTS 生成，不调用聊天模型。中英文确认、纠正、追问、取消和失效保护均以 Mock 测试，不将模拟成功称作真实英文麦克风或真实 Camera 测试成功。

同一目标与 Generation 避免重复追问；新目标或换代需要重新通过交互判断。开问前验证当前交互；发问后，回答始终关联源图卡片，不能应用到后来的另一物体。当前目标丢失、换代、来源不符或关闭卡片时取消。

本次新增门槛和问句使用本地元数据与已有跟踪，不增加云端视觉、聊天或 TTS 请求。交互逻辑与默认 UI 的联动通过模拟场景测试；真实摄像头下的询问召回率和误打断率仍需实测。

最终 Camera、语音和相关回归 **1257 项全部通过**，包括背景不询问、失效目标取消、同物体去重、自然中英文问句、来源卡片与修订绑定、仅提问几何不污染检测结果。此次门槛调整没有新增真实 API 请求；语音账本仍为2次、合计估算US$0.0003。

随后完成简问与追问 v2：Camera 与语音回归1277项通过，另行验证了37项中英文问句、两轮确认、方位来源和源图卡片集成测试。针对云端阶段期限追加33项回归：每轮预留完整播报、录音和 HTTP 时间，剩余时间不足则不开始该轮；各阶段再次检查，晚到结果保留费用审计但不采纳文本。测试使用临时数据库、模拟音频与模拟 API；没有新增云端调用。只读检查确认这台 Windows 同时安装了 `zh-CN`、`en-US` 的本地 TTS 和 ASR。此前中文短回答已有真实成功测试；本次英文收音和真实摄像头触发的完整两轮对话尚未实测。

之后做了两次免费本地英文实测，使用隔离的合成候选记录，不连接摄像头。用户确认回答了“Which one”，但两次 SAPI 均未给出有效转写，因此不能据此宣称英文实测通过，也没有确认真实识别记忆。结果分别位于 `data/Camera/voice_feedback_tests/local_en_dialogue_20261208T171601Z_666f3ba0/result.json` 和 `local_en_dialogue_retry_20261208T171917Z_91c58640/result.json`。

这轮已修正本地准备时序：ASR 与语法在播报前加载，播报完成后才连接麦克风，再响80ms提示音；初始静音等待显式设置为最多5秒，仍受原总时限控制。增加 `asr_preload_ms`、`listen_ready_delay_ms` 诊断，不降低0.75门槛、不把残缺短答猜作确认。相关49项回归与实际 PowerShell 语法检查通过；修正后的第二次真实收音仍未成功，后续应独立验证云端短语音通路。

随后按新增最多4次、预留上限US$0.004的授权，实际完成3次云端短回答转写，估算费用合计US$0.0003；未保存录音或连接摄像头。英文得到“Which one?”与“Oh yes, it is.”，中文得到“呃，哪个？”。初版严格语法未处理语气前缀，均保留了真实原文而没有误确认。现已允许最多两个白名单语气前缀及意图内逗号，仍拒绝犹豫、否定歧义和多类别。使用这批真实转写离线重放后，英文澄清加确认通过，中文正确进入澄清；原始试验报告与原数据库不改动，重放只写独立测试库。这不是重新录音成功的声明。报告见 `data/Camera/voice_feedback_tests/cloud_bilingual_dialogue_20261208T172543Z_99243291/result.json` 与 `parser_replay_result.json`。剩余一次授权尚待新流程的真实验证，不自动增加调用次数。

预热采集、约3秒静音提醒及自然短答修正后，Camera 与语音完整回归1316项通过。随后对准备阶段预算与 ADC 时钟缺失补充防护，相关63项测试通过：设备或时钟异常不能当作用户沉默，也不能上传无效录音。新流程没有额外真实 API 请求；预热后的实际声卡延迟及静音提醒仍待用户就绪后验证。

## C Bright 中文声线（2026-12-08）

用户明确选定原始 C Bright 试听作为声线参考。配置是 `data_collection/Camera/voice_profile.json`，参考音、模型和提问缓存位于 `data/Camera/voice_profiles/c_bright/`，均被 Git 忽略。使用本地 Qwen3-TTS Base 的参考音频功能生成新台词，没有用固定试听句冒充其他问题，没有上传参考音、训练模型或调用收费 API。生成音色的相似程度仍需用户判断；这不代表已完成怪兽叫声或英式英语。

运行时按完整文本、语言、声线版本及参考音哈希命中缓存，验证 WAV 格式、时长和 SHA-256 后播放。采集线程不加载或等待模型。缓存发布有写锁和原子目录提交，同一键不覆盖历史音频。用户回答仍只按原流程在内存中采集；持久化的只是电脑生成的提问音频。首批 7 句为扬声器、手机、相机、显示器、电路板的简问、黄色框扬声器澄清，以及“你指的是哪一个？”。

中文缓存未命中时，当前配置 `cache_miss: system_with_notice` 会在终端明确提示，暂用原系统声说出准确原文，保留任意物品名的提问功能。要严格禁止换声，可改为 `unavailable_keep_text_card`；此时未缓存的问题只保留文字卡片。C Bright 英文及英音未经验证，返回 `c_bright_english_not_verified`，不会静默换成美音。英文现使用下节已批准的独立 native 声线；本机美式系统声受英文批准名单限制，不能用 system 选项绕过。

检查缓存和试听（后者只播放，不收音、不开摄像头、不发 API）：

```powershell
py -3.12 -X utf8 -B scripts/preview_voice_profile.py --voice-profile c-bright
py -3.12 -X utf8 -B scripts/preview_voice_profile.py --voice-profile c-bright --demo --play
```

离线补充精确台词；工具复用独立 TTS 环境，模型每批只加载一次，已命中缓存不重新合成：

```powershell
py -3.12 -X utf8 -u -B scripts/prepare_c_bright_voice.py --preset common
py -3.12 -X utf8 -u -B scripts/prepare_c_bright_voice.py --text "那是键盘吗？"
```

已实际通过 209 项语音回归及 4 项启动器回归，两段 PowerShell 脚本语法检查通过；本地生成首批 7 句均可命中缓存。正式缓存播放接口已完成“那是扬声器吗？”和黄色框澄清两句，音频分别 1.92 秒和 3.44 秒。此次没有开启麦克风或真实 Camera 问答，也没有新增 API 请求。8 秒播报阶段为启动和释放保留 0.5 秒，预检会在准备麦克风前处理超过 7.5 秒的缓存。旧的长时间生成不能塞入播报阶段；本地首次合成约需 6–13 秒，所以先离线准备，再播放缓存。重启已有采集程序后即可读取新的声线选择，原有录音和云端授权开关保持独立。

## 统一动态语音输出（2026-12-08）

当前正式配置由用户最后一次确认：**英文用旧版温暖英音，中文用 C Bright**。英文对应旧 11 秒 Warm B 试听样本（SHA256 `f539a89689774c94b90b9a67c941b1482b6f217b27a5ee7ee495a5478376e8bb`），版本为 `cosyvoice_native_warm_v2`。原生 CosyVoice3 zero-shot 同时保留原参考音及转录，只使用选定的 warm/cheerful/curious 短前缀，速度 1.0，无额外 DSP。中文仍用本地 Qwen3-TTS Base 参考 C Bright。两个语言使用独立环境，以免不同 transformers 版本影响 Camera 依赖。`en-US` 是既有识别/缓存语言键，英文发声使用用户认可的英音参考。

内容和声线分开：AI 可以生成新的文本，再交给 `configured_dynamic_speech`，不需要事先录好每一个句子。问题、回答、澄清和提醒遵循相同的语言配置。这个入口只负责朗读已有文本，不会自行调用 LLM 生成回答，也没有新增通用聊天代理。

```powershell
# 默认只合成并检查；增加 --speak 才实际播放，不打开麦克风/摄像头或调用 API
py -3.12 -X utf8 -u -B scripts/speak_assistant.py --language en-US --text "What would you like to work on today?" --speak
py -3.12 -X utf8 -u -B scripts/speak_assistant.py --language zh-CN --text "今天想先做点什么呀？" --speak
# 私人回答可通过 --stdin 输入，避免将文本放进命令行历史
py -3.12 -X utf8 -u -B scripts/speak_assistant.py --language en-US --stdin --speak
```

AI 组件可复用一个服务实例，而非每句重载模型：

```python
from data_collection.Camera.voice_profiles import configured_dynamic_speech

with configured_dynamic_speech(enable=True) as speech:
    request_id = speech.request(ai_reply_text, "en-US", purpose="answer")
    # 在应用后台查询 speech.poll(request_id)，主预览/对话 UI 继续更新。
    result = speech.wait(request_id, timeout=180)  # 仅后台或 CLI 等待
    if result.state == "ready":
        speech.speak(request_id, enable=True)
    else:
        show_text(ai_reply_text)
```

服务按需为每种语言启动一个本地子进程并复用模型，按完整文本、语言、参考音哈希、版本和生成配方去重；同一服务实例内可复用精确匹配的 RAM 音频。常用句静态缓存优先，原有七句英文已用 Warm B 重新准备。新动态回复的文本和音频默认只留在有界内存中，不保存问答音频历史；关闭服务或到期后清理。离线模型、参考音与安装路径元数据保存在被 Git 忽略的本地 `data/Camera/voice_profiles/`，不自动下载模型。若临时 Python 环境被系统清除，返回不可用，需重新准备相应本地环境。

回答最多 2400 字符，按原文分成最多 16 段、每段最多 25 秒、总共最多 120 秒；不改写回答来匹配旧录音。面向麦克风的短问句仍是最多 240 字、单段 7.5 秒。初次合成在原问答计时开始前后台准备；准备好后重新检查物品身份与上下文，之后才使用原来的有界提问/录音流程。动态澄清和重问仍受原 conversation 时限约束，未就绪则保留文字，不延长录音/API期限。没有显式语音启用时不加载模型、播放或开麦。合成失败、超时或声线变化都不改用另一种系统声。

本地 CPU 对新句子合成可能需要数十秒；异步准备保证不阻塞 Camera 预览，并不等于低延迟即时对话。固定参考和配方有助于保持音色，不能保证每句话的情绪和声线听感完全一致。常用句缓存和同进程复用模型用于减少等待。麦克风、云端转写及视觉 API 的授权保持独立，本次接入不发任何云端请求。

测试命令：

```powershell
py -3.12 -X utf8 -u -B -m unittest discover -s tests -p '*voice*.py'
py -3.12 -X utf8 -u -B -m unittest tests.test_dynamic_speech tests.test_camera_learning_baseline_launcher
```

实际本地合成验证：两种语言各用两句不同的新文本，均成功返回内存 PCM；每种语言两次生成使用同一子进程，相同文本再次请求命中同一请求 ID。英文短句冷启动 43.265 秒、已加载模型后另一句 18.125 秒；中文分别 27.094 秒和 9.921 秒，生成音频约 2.08–2.48 秒。中文还检查模型是否正常结束，达到 token 上限而未结束的音频不能当作完整回复。此轮只验证合成与声线配方，没有播放新句、收音、打开摄像头或调用 API；四句听感没有声称经过用户逐句复核。267 项语音回归通过，包含初次语音准备不消耗原提问 TTL、背景状态变化取消任务、准备期间不打开麦克风和不切换声线。

最终回归共 **293 项通过**：267 项语音测试、22 项动态语音测试及 4 项 Camera 启动器测试。覆盖队列/内存上限、TTL 取消正在合成的任务、旧声线结果失效、正常及强制进程清理；单元测试使用假模型与假音频硬件，真实模型结果仅指上面的四句本地合成。

下面保留旧版试听和实现记录；其中的 4%变速、系统声回退、pending 限制及旧英文版本描述均是历史状态，由本节的最终选择取代。

## CosyVoice 英文参考声线实验记录（2026-12-08）

当前启用版本：用户试听并接受了原生零样本复刻，随后要求节奏更俏皮、活泼、亲切。正式配置现在选择独立的 `cosyvoice-native`，保留完整参考文本和参考语音条件，离线用 FFmpeg `atempo=1.04` 做轻微节奏加快，不使用口音/风格指令、变调或怪兽叫声。用户认可的是基准声音；其余新台词没有声称逐条经用户确认。“亲切／俏皮”是听感目标，不是自动测试能证明的指标。

新7句缓存在 `data/Camera/voice_profiles/cosyvoice_native/cache/`，原始语音和独立节奏发布审计在 `raw/` 与 `preparations/`；旧 Qwen 缓存及失败试音全部保留。`approved_english_profiles` 仅批准 `cosyvoice-native`，旧 `cosyvoice-english` 和本机美式系统声不会绕过选择；原临时 pending 标记已解除。英文缺少精确缓存时保留文字，不自动换声。中文 C Bright 及其既有回退不变，语音/录音仍需原有显式启用。

补台词分两步：先原生合成 raw，再固定4%节奏处理并发布；正式播放不加载模型或做实时 DSP。节奏配置已冻结在 profile 版本 `cosyvoice_native_reference_v1`，若以后改变需创建新版本，不能覆盖已有缓存。

```powershell
py -3.12 -X utf8 -u -B scripts/prepare_cosyvoice_native.py --text "Is that a keyboard?"
# 将上一步输出的manifest路径交给离线发布工具，并提供已有FFmpeg绝对路径
py -3.12 -X utf8 -u -B scripts/prepare_cosyvoice_native.py --publish-staging MANIFEST_PATH --ffmpeg FFMPEG_PATH
py -3.12 -X utf8 -B scripts/preview_voice_profile.py --language en-US --demo --play
```

节奏真实信号检查：440Hz合成音处理后主峰439.94Hz，1秒变为0.9615秒；已接受的1.84秒短句变为1.7487秒。只证明此处理的节奏／音高行为，不证明所有台词的情绪或口音。原始音频 SHA 保持不变。以下为此前的实验过程，早期 pending 和未确认状态由本段当前配置取代。

已通过246项语音回归及4项启动器回归；新节奏处理和仅批准 native 英文声线的边界包含其中。两句正式缓存实际播放完成：简问1.7487秒、黄色框澄清4.6718秒；没有开启摄像头、麦克风或 API。首次原生 raw 准备约136.5秒，模型每批仅加载一次；播放缓存不需要模型、FFmpeg或实时合成。raw与全部旧实验未改变，节奏发布和只读校验报告位于 `preparations/20261208T210520Z_acbe99f8/`。

后续用户反馈仅加快4%仍然呆板，需要实际语调和节奏变化。当前已认可的声线及v1缓存继续保留；另做原生 zero-shot 同声线韵律试听：标点变化，或在 `endofprompt` 前加入很短的温暖好奇提示，仍完整保留参考文本及参考语音条件，不走此前导致偏差的 `instruct2` 路径。该方法只提供候选，不保证情绪或音色一定符合，未经试听不覆盖正式缓存。

实际语调实验 `20261208T212031Z_prosody_799e2df4` 已完成：温暖好奇前缀版1.6秒，标点停顿版2.4秒。模型只加载一次，两版保留相同原版参考音／原文，分别在推理前重置seed303；均为真实 native zero-shot，未加全局语速或变调处理。两条均通过PCM24k单声道、有限值、非静音检查，已按“当前版→温暖好奇→停顿”播放并重播。用户尚未选择，正式v1缓存未改变，没有API、收音或新模型下载。

用户随后要求第二版说更长的不同内容。`20261208T212513Z_long_warm_2078ff75/b_warm_prefix_long.wav` 沿用第二版全部语调与参考参数，实际时长11秒、生成55.5秒，已本地播放。该长句仅作试听，没有放宽正式8秒播报/录音边界，也未发布正式缓存。原音哈希不变，0 API、0麦克风、0新下载；听感仍需用户评价。

用户反馈该长句「挺好的」但稍生硬，希望再生动一点。单变量候选 `20261208T212920Z_lively_warm_d70e0c6e/lively_warm_long.wav` 保持同一文案、原参考／转录、seed303及模型设置，仅将短提示调整为更日常聊天、有表达起伏的方向；实际8.76秒，生成49.656秒。已按前版11秒→新候选播放。未使用额外变速、变调、口音指令或instruct2；原参考哈希不变，正式v1缓存未改。是否更自然以及音色／英音是否保留，仍以用户试听为准。

最新更正：用户明确确认 **CosyVoice 原版本来就是英音**，要求保留其原口音与音色，不需要改造口音。偏差出在生成结果未能复刻原音。原 7 条 Qwen Base 英文缓存保留但暂停正式播报，指令式英音候选也已被否定。配置 `english_voice_pending_reason: british_english_required` 会在本地播放、麦克风准备及云端请求之前返回不可用，包括显式系统声选择；禁用语音时仍不读配置，中文 C Bright 不变。下面英文命令可作历史检查，但限制解除前会返回 `british_english_required`。原音已被用户确认，不代表任何生成结果自动合格。

用户明确选择 `data/Camera/voice_demos/cosyvoice/cosyvoice3_05b_en_natural_official.wav` 作为英文声音，并确认原音是所需英国口音。`selected_profiles_by_language` 将 `zh-CN` 保持为 `c-bright`，将 `en-US` 路由到独立 `cosyvoice-english` 缓存。`en-US` 是现有英文识别接口和缓存的语言键，不能据此推断原音是美音；原始研究标签已保留旧值并附上用户更正。新生成的台词仍需单独确认。

新台词复用已有本地 Qwen3-TTS Base 的参考音频生成功能，参考文本为官方样音的实际原文。未安装或冒称正在运行 CosyVoice 推理引擎，未用样音中的固定句子冒充提问。音色相似程度仍需用户试听。原音来源记录为官方学术演示，尚未确认产品再分发或商业声音使用许可；本轮仅作用户要求的本地参考实验。

英文参考、生成记录和精确台词缓存位于 `data/Camera/voice_profiles/cosyvoice_english/`，全部被 Git 忽略。原始样音和 C Bright 缓存保持原样。英文缓存缺失时返回不可用并保留文字卡片，避免静默换声；可离线补充精确台词。所有缓存均按完整文本、语言、声线版本及参考音哈希隔离，8 秒播放阶段预留 0.5 秒启动裕量。选择英文声线不自动启用麦克风或云端转写。

```powershell
# 只检查缓存；增加 --play 才播放，不收音、不发 API
py -3.12 -X utf8 -B scripts/preview_voice_profile.py --language en-US --demo
py -3.12 -X utf8 -B scripts/preview_voice_profile.py --language en-US --demo --play
# 离线生成新增精确英文台词；复用已有隔离模型环境
py -3.12 -X utf8 -u -B scripts/prepare_cosyvoice_english.py --text "Is that a keyboard?"
```

待英国口音试听确认并解除临时限制后，重启原采集程序，在原启动命令中使用 `--voice-language en-US` 可选择英文对话；该键是识别接口的语言配置，不是口音证明。原来的 `--local-voice-feedback` 及云端授权仍独立生效，默认不收音。

本次中英声线接入的 223 项语音测试及 4 项启动器测试通过；英文启动配置的 `--prepare-only` 实测确认 `camera_opened=false`、`cloud_audio_enabled=false`、`api_calls=0`。这些测试不代表已实测麦克风或证实生成声音与参考完全一致。

已本地生成并发布 7 句英文精确缓存，音频长度 1.68–3.92 秒；正式播报接口实际播放“Is that a speaker?”（1.84 秒）和黄色框澄清（3.92 秒）均完成。原始样音、生成过程与发布报告分别保留，没有上传音频、新下载模型或启动训练。

### 保留 CosyVoice 音色的英音实验

之后用户明确要求保留所选音色、尝试英国口音。本次在独立临时 CPU 环境安装原生 CosyVoice 3，下载并校验约 5.43 GB 必要模型文件；原 Camera 和 Qwen 环境不变。这与上一段复用 Qwen 生成的 7 句是两个独立实验，旧缓存没有改名、重标口音或覆盖。

实验使用原生 `inference_instruct2`，两组共享同一原始参考音、诊断文本和 seed 303，分别使用普通指令和 British English 指令。官方接口支持参考音频和指令，但官方支持指令列表没有明确列出英国口音，因此必须试听，不能把输入指令当作效果证明。文本为 `Could you pass the glass of water? The camera is beside the computer.`，用于同时检查词句、口音和音色。

```powershell
# 复用已准备的独立环境、源码及模型；每条实际合成最长300秒，CPU四线程
py -3.12 -X utf8 -u -B tmp/cosyvoice_british/run_experiment.py --mode both --inference-yaml
```

每次生成独立保存到 `data/Camera/voice_demos/cosyvoice_british/experiments/<实验ID>/`，包含普通版与英音候选 WAV、输入指令、运行日志、结果状态及配置差异。为适配 Windows，只在实验源码副本中使用 soundfile 读取 WAV、去除未用训练日志导入，并裁去 YAML 训练段；神经网络定义、参数和官方原件保持不变，修改有 diff。每条通过独立子进程限制运行时间，失败即停止；不播放、收音、调用 API 或自动发布正式缓存。

模型固定版本为 `FunAudioLLM/Fun-CosyVoice3-0.5B-2512@29e01c4e8d000f4bcd70751be16fa94bf3d85a18`，源码为 `074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc`。下载和哈希审计在同目录上层，原型代码位于 `tmp/cosyvoice_british/`。英国口音待确认的配置门控已有 8 项新增测试；含原有回归共 231 项语音测试通过。这些测试只证明路由和资源边界，不证明候选音频口音正确。

首次真实对照 `20261208T204209Z_54ce35fc` 已完成：普通版 4.68 秒（生成 31.781 秒），英音指令候选 4.96 秒（生成 33.094 秒），另有每组约 7–8 秒模型加载。WAV 格式、非静音、哈希与同参考/文本/seed 均通过只读校验；13 个官方模型文件及原参考 SHA 保持不变。两段及原样音已通过本机扬声器播放，无麦克风或 API。播放成功不代表英国口音已确认，正式英文仍待用户试听反馈。

用户之后明确否定该指令候选：「这完全是美音啊，而且音色也不像」。本实验按失败记录，不发布正式缓存，不重复用同一口音指令继续碰运气。英文门控继续保留，中文 C Bright 不变。进一步只尝试一次原生 Voice Conversion：已存在的英式样音供发音内容，用户选定的 CosyVoice 原音供目标音色；这是另一种方法，不能宣称必然保留口音或音色，必须另行试听。

用户澄清原版本来就是英音后，Voice Conversion 已完成但未播放，标记为被新方向取代。改用原生 `inference_zero_shot`，同时提供原音、对应原文和参考语音 tokens，不加口音/风格指令。单次实验 `20261208T205309Z_reference_clone_a02359fd` 生成 `Is that a speaker?`（1.84秒，生成18.25秒），通过 PCM24k 单声道及非静音检查，原参考哈希保持不变，已与原音依次本地播放。SDK 提醒短句相对参考文本较短，故此条只作为音色试听，不据此宣称整体口音合格；仍未发布正式缓存、收音或调用 API。
