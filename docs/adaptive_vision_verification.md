# Accuracy-first 物体复核与个性化识别记忆

## 固定类别与人工纠正数据库

当前新采集默认 `--camera-taxonomy fixed_v1`，类别版本为 `focusbuddy_camera_objects_v1`。固定输出层使用 `canonical_object_class` / `canonical_candidate_class`，中文名为 `object_class_zh` / `candidate_class_zh`：电脑、笔记本、台式机、显示器、电视与电脑屏幕统一为 `monitor`（显示器）；手机为 `cell phone`（手机）；相机及可明确识别的相机产品名为 `camera`（相机）。键盘、鼠标独立；手机和平板及其屏幕不并入显示器。不认识的具体物品名称继续保留，不把所有陌生物品强行算成“其他”。未知状态不会因类别合并变成确定。

AI 提示词要求已知类别使用固定词；应用层再做同一映射。原始 YOLO、API 原响应、置信度和框不改；旧离线试验默认仍用原配置，可用 `--camera-taxonomy legacy` 显式保留旧运行类别行为。新运行的 TV/laptop 等同组词切换不再作为新的类别冲突。类别规则改变带来的评分差异必须与真正训练后的识别变化分开。

2026-12-08 已把同一套 104 条人工答案生成新版类别标注，并将其中 79 条明确物体答案导入本地数据库；14 条无物体、11 条不确定没有作为正样本导入。重复导入测试为 0 新增 / 79 重复。导入来源、原名称、图片哈希、统一类别、审核者均保留；它们是用户确认的**类别**，不是已经人工确认完整边框的训练真值。

数据库位置：`data/Camera/cameraActivityDataCollection/verification/recognition_memory/users/local/recognition_memory.sqlite3`。后续人工更正会写入新修订及审计，并使旧训练样本失效。相同连续轨迹中有效的用户纠正优先；不同会话／不同轨迹的相似外观只作建议，不自动认定为同一个物体。存入数据库不是 YOLO 权重训练，也不能保证下一次识别必然正确。

```powershell
py -3.12 -B data_collection/Camera/recognition_memory_cli.py --user local list --status USER_CONFIRMED
py -3.12 -B data_collection/Camera/recognition_memory_cli.py --user local correct RECORD_ID "相机"
# 导入已人工核对的旧 review；不复制训练图片、不发 API。
py -3.12 -B data_collection/Camera/recognition_memory_cli.py --user local import-review OLD_REVIEW --taxonomy-version focusbuddy_camera_objects_v1
```

实际派生标注和同口径评分保存在 `verification/taxonomy_reviews/taxonomy_2026-12-08T070145.268275_0000_5e7805bd/`，包括 `mapped_human_labels.json`、`taxonomy_predictions.csv`、`evaluation.json` 及 `report_zh.md`。它们是**原图及旧模型结果的类别投影**，不是新 API 结果或训练成绩。原始 104 答案及旧 47 项评分未覆盖。

训练准备、已填好类别的边框核对和双模型新视频对照，见[评价与训练准备](verification_evaluation.md#训练准备与新视频前后对比)。

## 2026-12-08：保留 320×240 的改进

不修改摄像头分辨率或固件，也不更换 YOLO26m / Pose 权重。本轮只运行本地模拟与回归测试，未发送新的云端请求；没有新的真实识别准确率结果。

- 正式整帧路径区分“YOLO 返回过手机候选”和“通过 0.90 门槛的本地手机证据”。低分误检不能直接把手机汇总状态写为 present；当前有效且空间匹配的 AI 纠正需要参与汇总，原始 YOLO 数据保留。
- `adaptive_verification_v6` 同时保留同一轨迹、同一外观及类别证据下的 AI 不确定结论，避免下一帧被同一条高分 YOLO 误检直接改回确定；出现新的外观或类别证据时重新评估。
- 没有可靠手机证据时，整帧手机复核不依赖两只手腕都可见。它保留连续的场景证据，避免 Pose 降频产生的 SKIPPED 帧不断打断等待窗口；不会虚构手腕位置或宣称双手空闲。请求仍按事件合并、去重并受既有预算限制。
- 新增可选 `--ai-context-crops`：完整无标注画面始终作为第一张输入，再附最多两张来自**同一帧**、带上下文留白的目标细节。裁剪不放大、不增强或恢复不存在的像素；输出框仍以第一张完整画面为坐标参考。记录视图范围、输入尺寸和像素哈希，原始 YOLO 类别不变。这是待验证的输入策略，不能保证提升精度。

额外视图可能增加输入 token 与费用，因此默认关闭；`--ai-max-context-crops` 可设为 1 或 2，`--ai-context-crop-padding` 默认为 0.35。启用后会提高单次保守费用预留，已有单次、小时及每日上限不自动提高，预留不足直接拒绝启动。历史保存帧对照实验保留原先单图配置和分数。

先验证本地采集和状态流程（Mock 会拒答，不是真实 AI 识别）：

```powershell
py -3.12 -B data_collection/Camera/live_yolo.py --imgsz 640 --ai-verification mock
```

这里 `--imgsz 640` 仅是已有 YOLO 模型的内部输入尺寸，相机仍采集 320×240；不代表增加了原生细节。真正启用多视图云端复核，需要在原有明确授权的 OpenAI 命令中追加 `--ai-context-crops`，并显式配置足够的原有预算。本轮没有启动付费复核。

评价流程另增加独立原图拖框入口，见[独立人工框评价](verification_evaluation.md#独立人工框评价)。评价改进本身不会改变识别输出，不能用新的统计方式宣称算法精度提高。

本轮实际验证：815 项 Camera 相关回归测试通过，包括 9 项手机汇总／场景回退测试、6 项多视图输入测试、独立标注及预算验证。全部是本地临时数据、合成输入或 Mock；未新增摄像头实测或云端识别，标注 GUI 尚未进行人工操作验收。可重跑针对性检查：

```powershell
py -3.12 -B -W error -m unittest tests.test_verification_accuracy tests.test_verification_engine tests.test_verification_provider tests.test_verification_integration tests.test_verification_independent_review
```

本模块接在现有 Single Camera 的 YOLO26m → Pose Heavy → Motion → Dynamic Hand ROI 后面。它输出 **Object Identity Evidence** 与 **Hand–Object Relation Evidence**，不输出 ON_TASK/OFF_TASK 或最终 Activity，也不改变原始模型类别、Pose 过滤规则、模型权重及 Benchmark。

当前默认复核阈值为0.90，并增加独立手机缺失检查、屏幕候选及头部方向上下文；具体几何定义、UNKNOWN原因和开关见[区域与候选说明](camera_attention_roi.md)。头部方向上下文不等于精确视线或已经确认的工作区。

**当前复核范围是整张原图**：ROI 仅作为触发及关注位置。同帧多个目标合并为一个异步请求，AI 独立输出整幅画面的多个物品；`scene_annotation` 保留每项名称、位置、来源帧及不确定性。目标身份按空间匹配分别判断，usage/费用只计一次。历史裁剪实验保持原样，不使用新规则改写旧结论。

整帧升级后，相关 Camera 回归共720项通过，均使用合成图像、临时文件和 Mock，未追加真实 API 请求或摄像头准确率实验。本文后面的570项及早期收费试验属于各自版本的历史结果。

随后增加 AI 优先决策，当前版本 `adaptive_verification_v4` 的 Camera 联合回归732项通过，包括明确 AI 类别纠正 YOLO、稳定缓存、异步顺序和用户纠正优先。未新增真实 API 请求，也没有重算历史准确率或重标旧实验。

## 默认与运行

默认 `--ai-verification off`，现有命令行为不变。先使用 Mock 检查连接和数据流：

```powershell
py -3.12 data_collection/Camera/live_yolo.py --imgsz 320 --ai-verification mock
```

Mock 不使用密钥、网络或视觉 AI；默认回答 `unknown`，不会伪装为已经识别了画面。测试与离线回放可以注入固定 Mock 响应。模型仍只加载一次、摄像头仍只有一条连接。预览底部额外显示复核状态，不覆盖 YOLO 框。

关闭复核：省略该参数或使用 `--ai-verification off`。`--recording-mode ephemeral --ai-verification mock` 只在内存运行，不写复核历史、预算数据库或识别记忆。该模式不能启用真实云端请求，因为严格跨重启预算需要持久账本。

## 自适应触发

1. 按空间重叠与局部外观描述进行轻量、类别无关的连续追踪。Track ID 是当前可观察连续性标识，不是生物或永久物体身份。
2. 为每个候选保留当前检测置信度、时间一致性、类别冲突、轨迹状态、手部 ROI 可靠性、图像质量、缓存有效性及启发式信息增益。`expected_information_gain` 是排序依据，不是经过校准的信息论测量。
3. 当前低分复核阈值为 **0.90**（早期版本为0.70、0.80）；普通低分候选先积累短时证据，再选择清晰帧。默认证据窗口 0.7 秒、选帧窗口 0.3 秒，选帧最长 1.2 秒。有明显类别冲突或重要物体变化时允许立即复核，不采用固定 30 秒禁调冷却。
4. 即使分数高，连续同一物体出现类别冲突仍可复核。稳定一致、高分且无冲突时保留本地证据；这不等于经过人工验证。
5. 当前全画面及有效 Hand ROI 均没有返回手机时，优先建立独立 `phone_presence_check`，即使该区域已经有瓶子、碗等检测也要检查；缺失置信度为 null。手部位置用于提出关注目标，实际提交完整原图；同帧手机、关键物品及其他目标合并。不会将“没检出”当作“没有手机”，也不假装是置信度为零的检测。同一段稳定缺失事件去重；手机重新出现又消失、区域中出现明显新物体或重要画质改善时允许复核。没有可靠 ROI 时不虚构手部，其他有效目标仍可请求整帧检查；图像太差、预算耗尽或服务失败时明确记录未完成。全局手机与手部区域手机分别判断，区域级 AI 建议不能直接升级为某个具体物体的确定身份。
6. 图像太模糊、遮挡严重、追踪歧义或预算不足时保留 UNKNOWN。手与物体距离只描述空间关系，不用于否定手机类别，也不能证明正在持有该物体。

API 在后台有限线程池运行。候选及请求有数量上限，重复追踪证据合并；新冲突可以重新评估。暂存选帧只占内存，不默认写图。原始 frame/session/sample/track/generation 随请求保存；异步结果仅能应用于仍匹配的原轨迹。原轨迹离开、换代或场景重置后，迟到结果会记录但不应用到新物体。

可配置参数包括 `--verification-threshold`、`--verification-evidence-window`、`--verification-best-frame-window`、`--verification-track-gap`、`--verification-max-concurrent` 和 `--verification-max-pending`。参数不是精度保证，需要通过独立标注评价；等待窗口也会引入识别延迟和暂时 UNKNOWN。

## 缓存与长期记忆

短期 AI 缓存绑定同一 session、scene、track 和 generation，同时检查外观、空间连续性和类别矛盾。首次丢失、替换、歧义、外观改变、镜头移动或重连使缓存失效。不依赖固定桌面坐标，也不因名称相同、位置相近或旧记录存在而复用。

不同 Track 或不同会话中的相似记忆只提供候选建议，不能凭外观相似就确认为同一个物体。外观完全相同且在镜头无法观察时被交换的物体仍可能无法区分，这是视觉连续追踪的实际限制。

AI 输出支持 `confirmed_candidate / ambiguous / unknown / error / unavailable`。当前采用 **AI 优先**：明确、空间匹配且仍有效的 AI 复核类别作为最终识别结果，即使原始 YOLO 不同。原始 YOLO 保留，分歧只作为诊断，不单独造成 UNKNOWN；同一有效物体缓存继续采用 AI 答案，不因已经解释的稳定误检而每帧重新请求。新的类别组合、外观变化、替换及追踪歧义仍会触发失效和复核。

AI 自身不确定、无法定位对应物体、过期或调用失败时仍保留 UNKNOWN。结果注明 `identity_authority=ai`、`ai_adopted=true`；标签来源仍为 AI、状态 `PSEUDO_LABEL`、`is_ground_truth=false`。采用 AI 作为系统答案不等于已有人工真值，不用于给自己打准确率分数或冒充人工训练标签。用户／人工明确纠正后保存新版本及审核来源，不修改原始 AI/YOLO 证据；同轨迹有效用户纠正优先于 AI 缓存。

每个用户使用独立本地 SQLite 目录，默认用户 `local`；用 `--verification-user user_a` 切换。没有自动跨用户共享、训练或模型替换。未保存像素的记忆包含局部颜色/纹理描述，因此仍属于私人数据，不能当作匿名公共数据。

默认场景跟随当前会话，重启后保守隔离。需要同一环境跨会话检索候选记忆时显式设置 `--verification-scene desk_a`；更换环境使用新名称。即使名称相同，也必须重新检查当前外观、空间和轨迹证据；跨会话结果仍只是建议，不能直接恢复旧物体身份。

## 本地记录与查看纠正

默认目录：

```text
data/Camera/cameraActivityDataCollection/
  camera_observations_v4_YYYY-MM-DD.csv   # 原始 YOLO / Pose / Motion / Hand ROI，保持原 schema
  verification/
    camera_verification_v1_YYYY-MM-DD.csv # 独立物体证据、决策原因、原始请求身份、usage/延迟等
    budget_mock.sqlite3                  # Mock 与真实请求分账
    budget_openai.sqlite3                # 跨重启/进程的滚动小时与24小时预算
    recognition_memory/<user>/...         # 元数据和独立授权的训练样本
```

日期按 UTC。异步结果行沿用原请求时间和 ID，不伪装为返回时的新帧。复核使用新文件，不向历史 CSV 添加不兼容列。`minimal` 只写复核摘要，`ephemeral` 不写历史。默认原始视频与图片仍不保存；已有显式测试视频功能独立保留。

```powershell
# 查看记录，复制 record_id 后查看原始证据／纠正
py -3.12 data_collection/Camera/recognition_memory_cli.py list
py -3.12 data_collection/Camera/recognition_memory_cli.py show RECORD_ID
py -3.12 data_collection/Camera/recognition_memory_cli.py correct RECORD_ID "camera"

# 仅在你亲自核对后才加 --human-verified；框审核是另一个独立声明
py -3.12 data_collection/Camera/recognition_memory_cli.py correct RECORD_ID "camera" --human-verified --bbox-verified

# 默认预览30天保留期限清理；--apply 才实际执行
py -3.12 data_collection/Camera/recognition_memory_cli.py cleanup
py -3.12 data_collection/Camera/recognition_memory_cli.py cleanup --apply --include-training
py -3.12 data_collection/Camera/recognition_memory_cli.py delete RECORD_ID --delete-samples
```

CLI 的 `--user` 与采集的 `--verification-user` 必须一致。保留期限可用 `--recognition-retention-days` 调整；清理不会在后台擅自删除既有历史。用户删除记忆不等于删除原始观测 CSV，二者职责独立。

## 云端分析开关、隐私与预算

当前视觉复核默认采用 `gpt-6.1-sol`、推理强度 `medium`、`compact`结构化输出，见[模型说明](https://developers.openai.com/api/docs/models/gpt-6.1-sol)。输出上限8192 tokens、请求超时60秒。可明确选择 `live-terra` 比较[GPT‑6.1 Terra Medium](https://developers.openai.com/api/docs/models/gpt-6.1-terra)，或选 `sol61-max` 保留同型号Max的32768/180对照；不会自动切换。这些设置不保证低延迟或本项目320×240画面的定位准确率。显式 `live-fast` 与旧 `offline-max` 仍保留原 GPT‑6.2 Sol 配置，历史实验不会被改称新模型结果。

速度优先的可选配置为 `--profile live-luna`：使用[GPT‑6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna)、`reasoning.effort=none`、compact输出、8192 tokens、60秒超时。`none` 关闭额外推理，仍执行图片识别并保留整图上下文及可用的目标细节；不缩短可见结果字段或把未知强行改成确定。Standard费率按输入US$0.10、输出US$0.50／百万tokens配置，单次保守预留US$0.02，总预算不自动提高。这是待实测的轻量候选，不代表官方保证它在本项目中绝对最快或识别率与Sol／Terra相同。当前正式默认仍为Sol Medium，Luna仅显式选用；既有固定模型的收费计划也不会因此改成Luna。

只检查Luna启动配置，不打开摄像头、音频、密钥或云端：

```powershell
py -3.12 -X utf8 -B scripts/start_camera_live.py --ai-verification mock --profile live-luna --prepare-only
```

正常与闭环入口将本地问答的AI等待与云端请求超时分开：只有显式启用语音后，默认 `--voice-local-fallback` 才可在 `--voice-ai-wait-seconds 5` 后为可靠当前互动目标发起本地提问；可关闭或将等待设为0–30秒。它不提前采信未经确认的类别，不改变6秒回答开始等待，也不绕过来源、当前目标或手物关系验证。慢速双模型采样默认使用可覆盖的 `--verification-track-gap 3`，其余追踪身份、外观与类别冲突守卫保持。

已核对的 GPT‑6.1 Sol Standard 费率为输入 US$2、输出 US$10／百万 tokens，cached input为US$0.10、30分钟cache write为US$2.50；Terra Standard为输入US$1、输出US$5、cached input US$0.05、30分钟cache write US$1.25，见[官方价格](https://developers.openai.com/api/docs/pricing)。默认 `live` 两视图预留 US$0.25，`live-scene` 三视图预留 US$0.35，`live-terra` 两视图预留US$0.13，均覆盖8192输出上限及保守输入cache-write溢价；可选 `sol61-max` 两视图预留US$0.50。这是 token 上界预留，不是每次实际收费。普通启动器小时与日总估算上限仍为 US$2；三轮闭环全实验上限仍为 US$3。比较入口的既有总额也不随单次预留变更自动提高。固定US$0.25的旧离线探测入口可以准备默认Medium或Terra，但选Sol61 Max仍在请求前拒绝，不会擅自加额度。

程序持续检查账本状态：费用触顶显示 `AI COST LIMIT`，不足以预留下一次请求显示 `AI BUDGET LOW`，次数触顶显示 `AI CALL LIMIT`；配置与账本错误另行显示。终端提供中文详情，实时画面保留提示，本地识别继续。相同状态不逐帧刷屏；预留结算或滚动窗口释放后可提示恢复。统计包含估算与未知用量的保守预留，不将其冒充供应商实际账单；实验总账本也不会误标为每小时窗口。

本次开发不启用真实 API、不读取／复用密钥，不上传任何摄像头图片。未来主动启用需同时指定 `--ai-verification openai --allow-cloud-vision`，并明确配置模型、当前价格及能覆盖单次保守 token 预留的费用上限。密钥仅由 `OPENAI_API_KEY` 环境变量读取，代码不硬编码、不保存、不输出。复用／创建密钥需要单独决定。

未来启用模板（占位符须换成已核实的值；本次没有执行）：

```powershell
py -3.12 data_collection/Camera/live_yolo.py --imgsz 320 --ai-verification openai --allow-cloud-vision --ai-model MODEL_NAME --ai-input-usd-per-million INPUT_PRICE --ai-output-usd-per-million OUTPUT_PRICE --verification-max-request-usd RESERVED_COST --verification-hourly-calls 12 --verification-daily-calls 60 --verification-hourly-usd 0.5 --verification-daily-usd 2
```

云端发送选中的**完整无标注原图**，ROI 只作为关注位置，不发送整个历史或 YOLO 类别作为答案参考。画面可能包含手、人物、屏幕或私人环境，比旧版局部裁剪范围更大；`--allow-cloud-vision` 明确对应整帧发送。API 使用 `store:false`，但这不代表服务端绝不保留任何安全日志；启用前应理解服务提供者的数据政策。[图像输入](https://developers.openai.com/api/docs/guides/images-vision)、[结构化输出](https://developers.openai.com/api/docs/guides/structured-outputs)、[数据控制](https://developers.openai.com/api/docs/guides/your-data)。

整帧结果支持最多32项物品；当前 Sol Medium 默认最大输出8192 tokens，包含推理与可见输出。显式 `sol61-max` 对照保留32768 tokens。保守单次费用预留会重新计算，已有小时／每日及单次硬上限不自动放宽；预留不足会拒绝启动云端模式。画面模糊、遮挡或输出不足时保持 UNKNOWN，不声称穷尽所有物品。

请求提交前在持久账本原子预留次数和费用。滚动小时／24小时达到任一硬上限即拒绝发送。底层直接CLI默认 1 并发、最多4个待处理候选、12次/小时、60次/24小时、$0.5/小时、$2/24小时；单次预留必须覆盖所选模型、视图及输出上限的保守计算，普通启动器的多视图预留见上段。次数预算保守统计提交尝试，结果另记 `network_request_attempted`（未能确认时为 null），不把提交等同于实际收费。记录提供者可获得的 token/usage、估算费用和实测延迟；usage 不完整或请求异常时保守占用完整预留，不悄悄清零或无限重试。Mock 的实际收费为0。

金额依据人工配置的单价与 token 上界估算，不是服务商账单担保；价格配置错误会影响费用估算，应同时使用供应商项目限额。API 不可用、额度不足或本地硬预算达到上限时，继续本地推理或 UNKNOWN，不伪装成已复核。

## 训练样本：独立授权、先审后导出

云端许可不包含训练图片保存许可。即时记忆默认只存元数据；伪标签不能自动进入训练集。下面操作要求已确认类别、已审核框，并明确授权保存所选本地图片：

```powershell
py -3.12 data_collection/Camera/recognition_memory_cli.py save-sample RECORD_ID --image ORIGINAL.png --bbox X1 Y1 X2 Y2 --consent-save-training-images --bbox-verified --annotation-complete --group-id SESSION_GROUP --environment desk_a
py -3.12 data_collection/Camera/recognition_memory_cli.py export-training data/Camera/cameraActivityDataCollection/verification_training_export_v1 --class-map class_map.json --base-class-names coco_classes.json
```

`--annotation-complete` 只应在已审核图中所有应标目标后使用；未完整标注图片可隔离保存，但不能导出。图片、框和标签必须对应同一原始画面；确认类别不等于确认框。导出显式指定类别映射，`coco_classes.json` 是原模型按 ID 排序的名称数组；CLI 要求提供它以检查新增相机类别没有挤占已有 COCO ID。任何纠正都会使旧训练标签失效，要求重新审核。导出目录必须是新的，不覆盖历史。

没有实际训练命令或后台训练。后续独立微调须积累足够数量和多样性的人工审核图片/框，包含原有 COCO 类别回放数据；按关联采集时段、环境、用户分组划分，不能随机打散连续视频。评估新旧模型误检、漏检、UNKNOWN、延迟及原类别保持能力，达标后另行批准部署，保存基础模型和版本以便回退。更详细的评价与训练设计见[离线评价说明](verification_evaluation.md)。

## 怎样检查

保存原图的离线测速可使用 `scripts/compare_camera_vision_latency.py`，先对同三张 PNG 比较 `live`（Sol Medium）和 `live-terra`。`--prepare-only` 仅生成计划，`--mock` 仅验证流程；都不读密钥、不上传图片、不测真实模型速度。默认读取已结束实验的原预算账本，保留未知用量的完整预留，不会因改成 Medium 而清零。

若原预算不足，`--prepare-new-budget --experiment <实验目录> --source-plan <已准备的plan.json>` 只准备一个最多6次、额外估算上限US$1.20的独立计划，固定三张无标注原图、像素哈希和两套模型参数。它本身不是授权；新计划可用 `--new-budget-plan <新plan.json> --mock` 验证。真实执行还要求 `--execute --allow-cloud --authorization-receipt <单独授权回执>`，回执必须绑定这份计划及明确的图片上传、次数和费用许可。超时用量未知时继续保留预留，同一原图／模型任务不会自动重发。新计划也不会消除原实验尚未结算的费用。

测速记录实际返回状态、墙钟耗时和可获得的usage；没有独立人工标签时准确率保持null。模拟耗时、模型间一致程度和更低的推理强度均不能当作识别准确率提高的证据。

```powershell
py -3.12 -B -W error -m unittest tests.test_verification_engine tests.test_recognition_memory tests.test_verification_integration tests.test_verification_evaluation
py -3.12 data_collection/Camera/evaluate_verification.py --demo
```

测试覆盖同一物体缓存复用、物体变化/丢失/场景重置、迟到结果、用户纠正、伪标签隔离、独立保存授权、按组划分、预算/错误回退及无网络无图片持久化。演示图像与标签由程序生成，Mock 响应预设，**不是人工 Ground Truth 或真实 AI 效果**。

真实评价需要同一组有可信人工真值的物体事件，比较 Local-only、Always-verify-per-event、Adaptive 的 Precision/Recall、FP/FN、UNKNOWN、调用次数/小时、费用、延迟与错误缓存复用。需要同时查看逐观测指标和事件最终结果，不能用 AI/YOLO 一致度代替准确率，也不能隐藏等待导致的早期 UNKNOWN 或召回下降。没有真实标签／真实请求时不报告真实节费率或精度提升。

## 本次实际验证（2026-12-07）

Camera / YOLO / Pose / Motion / Hand ROI、媒体、离线 AI 工具与新复核／记忆模块联合回归 **570 项通过**。新模块覆盖 100 项，其中核心41、记忆35、接入及提供者11、评价13。所有图像均为临时合成数据或 Mock 输入；本次没有摄像头实机精度测试、真实 API 请求、训练图片采集或模型训练。

[最终合成回放报告](../data/Camera/cameraActivityDataCollection/verification/evaluations/verification_eval_20261207T163351Z_49da87de4150/report.md)包含 38 次观测、6 个事件、9.5 秒声明采样跨度：

| 策略 | Mock 调用 | 逐观测 TP / FP / FN | UNKNOWN 次数 |
| --- | ---: | --- | ---: |
| Local-only | 0 | 0 / 3 / 33 | 35 |
| Always-verify-per-event | 5 | 17 / 0 / 16 | 21 |
| Adaptive | 4 | 11 / 0 / 22 | 27 |

Mock 调用少1次（20%），但逐观测召回下降，UNKNOWN 增加。最终事件结果相同（TP3、FP0、FN2），Adaptive 首次识别平均多等约500 ms。两种统计必须同时查看，不能据此宣称已经实现“真实精度不降且省20%费用”。这些数据只能验证控制流程及揭示当前等待窗口的代价；正式验收仍需有代表性的独立人工真值和另行授权的真实 API 评价。

## 同屏真实 AI 对照与独立原图核对

`--verification-comparison` 在同一窗口左右显示同一源帧：左侧保持完整本地 YOLO/Hand ROI 标签，右侧显示整帧 AI 答案及具体不确定状态。异步返回后默认取有界内存缓冲中对应的来源帧，明确显示 source/live ID 和来源画面年龄，后台持续采集；L 切换复核来源／当前实时画面，Space 冻结，S 保存当前所见原图与对照。来源已经失效的框不会直接叠加到新物体上。明确且有效的 AI 结果可纠正 YOLO，不确定的 AI 候选仍需待确认。

`--verification-trial` 是单独的实验图像保存授权，会自动启用同屏对照；最多保留8个真实请求结果的源帧、同帧对照截图和评分记录。只有选中源帧落盘，其他帧只在有上限的内存环形缓冲中保留。`--record-test-video` 及 `--test-snapshot-interval` 控制完整对照预览录像和少量定时截图；这些实验图片不自动进入训练集。

```powershell
# Mock 录制，验证流程；不会进行真实识别或收费
py -3.12 data_collection/Camera/live_yolo.py --imgsz 320 --ai-verification mock --verification-trial --record-test-video --test-snapshot-interval 15 --max-seconds 80 --close-preview-on-finish

# 真实实验还需之前所述云端授权、模型、价格及预算参数
# 采集结束后，用终端打印的 trial 目录进行独立盲审
py -3.12 data_collection/Camera/verification_trial.py --review TRIAL_DIRECTORY
```

原图核对只显示原始画面和中性目标框，不显示模型答案。点击窗口后按键：1手机、2相机、3瓶子、4其他（包括键盘等）、0无物体、U不确定、Q结束。未核对、原图缺失、范围无法定位或人工无法判断的样本会单独计数，不伪造标签。

报告分别计算本地结果、AI候选、保守最终结果；手机/相机/瓶子/其他属于明确披露的粗分类，不能把“其他”内所有精细类别都判对当成80类检测准确率。结果只适用于本次经人工核对的选中候选，存在触发与采样偏差，不是整幅画面 mAP 或总体漏检率。没有人工标签时，准确率与提升均为 null。

2026-12-07 本轮真实会话 `43163d30fba740d690a3fac36b73e236` 已由用户授权复用密钥及最多8次、US$1预算：

- 视频和定时截图：`data/Camera/cameraActivityDataCollection/camera_test_media/camera_test_media_20261207T164842Z_eccd309284/`。
- 选中源帧、同帧结果截图、盲审标签及对比报告：`data/Camera/cameraActivityDataCollection/verification/live_trials/verification_trial_20261207T164847Z_66eda367b6/`。
- 实际 GPT-5.4 响应8次，已知估算费用 US$0.016765；达到8次上限后没有继续发送请求。模型 `gpt-5.4-2026-03-05`，输入/输出配置分别为2.5/15美元每百万token，来自[官方模型页](https://developers.openai.com/api/docs/models/gpt-5.4)。具体准确率以该目录完成独立人工核对后的 `report.md` 为准。
- 新增对照与试验模块后，联合回归 **602 项测试通过**。

本轮文件完整性检查通过：视频801帧、10 FPS、80.1秒，所有画面968×708；共298次实际采样，6组定时原图/对照截图及8组请求源帧/对照截图，源帧哈希与 frame/sample/time 对应检查一致。8次AI结果中4次明确候选、4次不确定；3次仍能应用于当前轨迹，5次因追踪变化不应用。输入2944、输出627 tokens。

用户随后完成 A–D 组人工核对：A键盘、B碗、C其他、D laptop。具体名称保存在 `human_labels.json.object_name`；“其他”未擅自细化，额外 E水瓶没有明确图像映射而不计分。报告现在优先使用具体类别，TV/monitor 不再与 laptop 因同属“其他”而判对。6张有具体名称的选中采样中，本地正确4张（66.7%）；AI候选正确1张（16.7%，另2次误判、3次UNKNOWN）；保守最终结果正确1张（16.7%，另5次UNKNOWN）。这轮没有改善，最终正确输出比例下降50个百分点；不能把仅接受1个且正确的条件精确率100%当作总体准确率。

结果、逐条原始类别、排除项及证据路径见本次 trial 目录中的 `reviewed_result_zh.md`、`specific_class_predictions.csv`、`specific_class_evaluation.json`。6张近重复采样来自3个物体组，不是6个独立物体，也不能推广为手机识别或所有场景的准确率。未提供具体名称时仍保留原来的粗分类评价；CLI会明确显示当前指标范围。

重要采样限制：8次请求全部发生在第一动作阶段的前19秒。后三阶段虽然完整录制，但已达到预算次数上限，没有新AI复核，因此本轮人工评分只能描述选中的第一阶段候选，不能宣称覆盖手机、瓶子、相机和遮挡的整体精度。所有尚未人工核对的准确率继续保持未评价。
