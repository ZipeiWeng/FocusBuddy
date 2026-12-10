# FocusBuddy A/B/C研究运行手册

本研究回答：已有本地检测和用户学习后，云端视觉还有多少额外价值？核心差值为C−B。A冻结原版YOLO26m；B加入本地用户问答、私有记忆与轮间训练；C在独立的同等流程上增加获准的视觉API。三者使用同一源帧、同一Pose Heavy及基于A人物框生成的同一动态Hand ROI。不更改原Camera入口、历史CSV或原型权重。

## 真实运行前的状态

- 新协议与真实入口已实现并通过合成回归，不能用这些测试声明识别准确率。
- 原ESP32连接检查实际得到7个YOLO OK样本、0次断流；当时NO_POSE，全部Hand ROI回退全画面，0张图片、0段视频、0次API、0次真实训练。
- 工程检查位于`data/Camera/cameraActivityDataCollection/ai_value_engineering_checks/studies/ai_value_bcecae7b91f04071/`。其无受试者动作检查不是正式A/B/C结果，不计泛化成绩。
- 云端默认关闭，C未获准时显示UNAVAILABLE／NOT_EXECUTED；不能填零准确率代替未测。

## 1. 独立本地用户学习入口

在项目根目录的PowerShell运行：

```powershell
py -3.12 -X utf8 -u -B scripts/start_camera_live.py --ai-verification local --local-voice-feedback --allow-training-images --record-video
```

此入口无需视觉API密钥，不上传画面或音频，不自动训练。英文沿用已选Warm B英音，中文可加`--voice-language zh-CN`沿用C Bright。用户回答只确认类别，自动框仍须通过原有连续帧、像素和边框质量检查才能变为训练样本。未检测到物体、低可信手腕或无明确互动时不会随意指认背景物品。

`--allow-training-images`与录制是独立的本地授权；不加时不保存训练图片。日常`ephemeral`行为和原有入口保持不变。

## 2. 冻结正式研究协议

下面是准备示例，类名与环境角色必须在正式评价前确定。可按实际测试物品增加类别。准备不启动设备、不读密钥、不收费。

```powershell
py -3.12 -X utf8 -B scripts/run_camera_ai_value_study.py prepare --baseline-manifest data/Camera/model_versions/baseline/401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7/baseline_manifest.json --include-coco-classes --class-name camera --class-name tablet --class-name speaker --class-name mirror --class-name other --environment desk_dev:development --environment changed_view:final_test --rounds 3
```

命令返回唯一`plan.json`路径。后面的`$studyPlan`设置为该路径：

```powershell
$studyPlan = '这里填刚生成的plan.json路径'
```

类别出现评价按同一帧的类别集合计算TP／FP／FN、Precision、Recall和F1。同类多个物体只计一次；不是检测框mAP。`--include-coco-classes`预声明本地模型的全部类别，再补项目新类别，避免真实椅子等因类别清单遗漏而被不公平计错。新的未声明类别仍保留原始数据，仅评分要求修订协议，不中断采集或悄悄归入other。80%目标和课程评分不是同一件事。

新的正式 C 对照在准备时使用 `--cloud-profile <选定配置> --cloud-usd <三轮合计金额>`。省略 `--cloud-calls`，全实验仅按费用上限控制。累计成本包括返回的用量估算和待结算的预留。剩余额度不足以预留下一次调用时，窗口会提示并停止新增付费请求，本地识别与语音继续运行。次数仍记录在实验报告里。历史有次数上限的计划按原协议运行。

冻结计划后，需要用户明确授权该轮画面上传与费用。仅准备计划不会构造云端 provider、打开摄像头或发送请求。

## 3. 同屏、同源实时采集

```powershell
py -3.12 -X utf8 -u -B scripts/run_camera_ai_value_study.py live --plan $studyPlan --environment desk_dev --capture-group desk_session_1 --round-number 1 --round-seconds 90 --max-wall-seconds 240 --local-voice-feedback --allow-training-images --record-video --save-review-frames --collect-pc-idle --execute
```

上排A／B／C均为同一frame_id的识别画面；下方实时原画不叠加旧结果。显示结果帧龄。摄像头过期时动作计时暂停，推理初始化不消耗动作时间。原始接收录像与推理线程分离；队列丢帧、固定FPS补帧均有记录，不称无损录像。

`--collect-pc-idle`是可选的同步输入证据，只调用原PC模块的系统idle秒数接口，不读取应用名、标题或键入内容，不修改PC模块／配置。单独保存2秒一行的私有CSV，与Camera按明确UTC区间做基础对齐；同一电脑接收时间不等于硬件时钟同步。`runtime_resources.jsonl`同时记录本Python及自有子进程的实测CPU／RSS／线程数，首次CPU暖机为null；CPU以单核100%为基准，RSS求和可能重复计算共享页。

- Q／Esc停止；S显式保存一对同帧原图／对照图。
- `--save-review-frames`按预先设定的每组动作中点选择最多4帧，不按模型对错挑图。
- M在开发采集中主动保存一张待补框原图，视频继续；默认归B，可用`--manual-review-arm C`选择C。然后运行终端打印的画框GUI命令。最终测试不允许此操作。
- 英文问题简短，指向当前可靠互动目标，用户问“Which one?”后才补描述。一个音频所有者避免B与C同时播放／录音，实际问句调用与回答用时单独审计。
- 正式实验仅启用自动问答，启动命令不加 `--assisted-voice-check`。V 键用于单独检查扬声器与麦克风，其问答记录不能计入正式提问、标签入库或训练成绩。Enter／空格只确认开始采集；测试者听到自动问题后直接回答实际物品名。
- 问答短测的准备画面显示左右腕点状态。开始前把待测物品举离桌面，让物品、手腕和手肘同框，再按 Enter。腕点可靠只说明手部区域可用，当轮仍需验证物体身份和连续追踪。

局部YOLO没发现物体时，不可能凭类别回答自动获得准确物体框；需用M的人工补框通道。没有可靠手腕时继续全画面YOLO，不推断双手空闲。

完成手工框审核后入库：

```powershell
py -3.12 -X utf8 -B scripts/admit_camera_user_review.py --plan $studyPlan --arm B --review-directory '刚才的manual_review目录'
```

## 4. 轮间训练与模型验证

先停止本轮，准备经过人工完整审核的seed配置；B与C使用相同的既有审核种子，以控制初始数据。当前可复用开发种子清单：

```powershell
$seedSelections = 'data/Camera/learning_seed_audits/audit_20261209T170247Z_a1c9b345/seed_selections.json'
py -3.12 -X utf8 -B scripts/run_camera_ai_value_study.py train --plan $studyPlan --arm B --seed-selections $seedSelections
```

默认仅准备。实际离线训练必须显式加`--execute`；不够新样本则SKIPPED。C用`--arm C`且只读自己的样本。训练在轮间运行，不把GPU／CPU训练负荷混进实时对比性能；A不训练。候选留在各分支，验证未改善不采用，不保证每轮单调上升。上述6帧种子为开发资料，不能代表新环境泛化。

通过验证并登记候选后，下一轮重启live加载该分支新权重；旧观测不改。关闭API、语音和记忆后的权重测试使用：

```powershell
py -3.12 -X utf8 -u -B scripts/run_camera_ai_value_study.py live --plan $studyPlan --environment changed_view --capture-group unseen_session_1 --round-number 3 --phase post_training_local_only --round-seconds 90 --max-wall-seconds 240 --record-video --save-review-frames --execute
```

最终测试不再收集训练标签、不写学习记忆。它覆盖实际测试机位和物品，不证明所有环境／用户都达标。

### 三轮学习曲线

| 时点 | A 冻结原型 | C 增强分支 | 判定依据 |
| --- | --- | --- | --- |
| 训练前 | 原始 YOLO26m | 同一份原始权重 | 保留起点分数及权重 SHA256 |
| 第 1 轮后 | 同一原版 | 第 1 轮结束时通过验证的权重 | 记录合格样本数、实际训练和采用状态 |
| 第 2 轮后 | 同一原版 | 第 2 轮结束时通过验证的权重 | 同上，保留父权重与候选版本 |
| 第 3 轮后 | 同一原版 | 第 3 轮结束时通过验证的权重 | 同上，记录跨环境差异 |

实时录像展示 A、B、C 对同一帧的系统输出。B 使用用户问答学习，C 同时使用获得授权的真实云端复核。每轮结束后，在分支独立的本地数据上训练并验证，冻结已采用的检查点；无合格样本或候选被拒绝时，保留原检查点并记录原因。

正式第 1 轮可以在用户同意保存本地训练样本后开始采集。首轮训练在采集结束、至少一个新样本通过相应分支的类别和边框准入检查后启动。语音答复或录像形成观察证据。若答复时跟踪中断，可以通过已有的 M 复核入口保存原展示帧，由用户核对实际物品与边框后入库。人工补审记入该轮干预次数。B 和 C 分开保存各自的来源。

既有 6 张审核原图可作开发种子，但其中没有相机类别。要验证相机表现，须使用带人工确认相机标签的独立采集组补充验证与留出评价。固定评测组后再比较每轮权重。

权重学习曲线用同一批独立人工核对的换机位、换布置原帧，统一回放 V0 和各轮检查点。全部仅启用本地 YOLO／Pose／Hand ROI，核对同帧出现了哪些类别，记录各轮 Precision、Recall、F1、重点类别漏检，以及相对冻结 A 的 F1 百分点差。训练或调参不接触这批原帧及评分；各轮检查点冻结后一次性评分。逐轮差距扩大是待检验的结果。实时云端纠正、用户回答和记忆复用的收益在实时系统评价中另报。

## 5. 人工评价与AI增益

```powershell
py -3.12 -X utf8 -B scripts/run_camera_ai_value_study.py prepare-review --plan $studyPlan --saved-sources '本轮captures/run_x/saved_sources.json'
py -3.12 -X utf8 -B scripts/run_camera_ai_value_study.py review --review '上一条返回的核对目录'
py -3.12 -X utf8 -B scripts/run_camera_ai_value_study.py export-review --plan $studyPlan --review '核对目录'
py -3.12 -X utf8 -B scripts/run_camera_ai_value_study.py evaluate --plan $studyPlan --references '导出的study_references_x.json'
```

沿用“这个类别对不对？有没有漏掉？”并要求整图确认；看不清的帧不强行计分。界面有候选提示，评价并非类别盲测，报告保留这一限制。任何参与学习的像素、标签辅助来源和相关数据组均排除出独立测试；不能将同一视频相邻帧随机划开后称跨环境验证。

报告同时比较C−B、B−A：类别P／R／F1、未知及失败、首次正确答案延迟、实际视觉API请求／估算费用、问句数／回答用时。超时不是免费，也不表示识别准确率0%。迟到AI答案保留原frame_id，不补写过去的实时决策。未执行真实云端C或缺人工参考时不宣称AI增益。

这里的`decision_latency_ms`包括同帧三分支共同推理和之前分支的处理时间，用于该对照系统的接收至决策延迟，不能当作A独立运行的速度。YOLO自身推理耗时、共用处理耗时、初始化样本和API异步耗时分别保留。

## 基础多源对齐与无设备复现

同时采集后，用`capture_summary.json`中的首／末源UTC和`pc_idle_collection.csv_path`指定区间，运行：

```powershell
py -3.12 -X utf8 -B scripts/analyse_sensing_alignment.py --camera-jsonl '本轮raw_observations.jsonl' --pc-csv '本轮pc_idle_samples.csv' --session-id sync_session_1 --start-utc '实际开始UTC' --end-utc '实际结束UTC，exclusive' --data-kind real-recording
```

它仅输出基础证据同现／缺失／错误与有条件的描述性相关，不生成Activity或ON_TASK。缺箱不向前填充；少于20个有效配对箱或零方差时，相关性为UNAVAILABLE。已经完成的12秒真实集成检查产生17次Camera样本和13次PC idle样本、0断流、8个共同有效2秒箱；无受试者动作且样本不足，不能据此推断行为或识别质量。报告在`data/Camera/comparison_exports/sensing_alignment_20261209T171900Z_8ac09102aaaa/`。

没有设备、密钥或私人样本时，可以独立复现协议／文件／关联检查：

```powershell
py -3.12 -X utf8 -B scripts/run_camera_ai_value_synthetic_demo.py
```

所有输出明确标为SYNTHETIC，模型字节和检测均为软件测试夹具，不创建人工真值，不计算识别准确率，不启动训练或网络。此入口用于检查可复现性，不替代真实测试。

## 数据目录与隐私

```text
data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_<uuid>/
  plan.json                        冻结类别、环境、基线、预算提案
  observations.jsonl               同帧A/B/C实际输出、问答／API／训练事件
  arms/A/                          冻结本地条件
  arms/B/{memory,training,...}/     独立User-only来源
  arms/C/{memory,training,...}/     独立AI＋User来源
  captures/run_<uuid>/
    raw_observations.jsonl         未覆盖的YOLO／Pose／ROI原始证据及配置
    saved_sources.json             原图像素／PNG哈希及采样选择规则
    media/                         仅显式启用的本地录像／截图
    capture_summary.json           真实采样、断流、录制及未验收项目
    runtime_resources.jsonl        当前Python及自有子进程资源，不含应用正文
    synchronised_pc_idle/          仅显式启用的OS idle秒数与时钟质量
```

所有运行目录独立且本地ignore，不覆盖历史CSV，不自动上传GitHub。原始图片仍含私人信息，分享课程数据应单独选择获准或合成样例。费用是按已选模型配置与usage估算，最终账单以服务端为准；未知扣费保留预留，不偷偷重置预算。

正式C的账本还用固定路径、plan SHA、SQLite元数据、持久guard及请求审计绑定跨轮总预算。账本／guard／请求记录异常时禁用云端并继续本地推理，窗口和终端提示需对账；不删除账本、不重建额度。此保护针对误删、回滚和崩溃，不声称能防止拥有本地写权限者同时恶意修改全部证据。

## 追加：本轮问答未触发的诊断与下一次验收

本节不修改前述运行结果。45秒本地试跑`run_58edba6607e0`中，用户确认画面和四组动作正常，但没有听到提问。修复后又进行了60秒试跑`run_e4ce37ed23b1`，路径问题已消失，实际提问仍为0；因此暂时不要将本地用户问答写成真人验收完成。

已经排查和修复的工程阻塞为：

- 完整冻结权重路径长232字符，被备用提问的200字符和记忆来源的160字符元数据限制拦住；现统一支持最多4096字符，并通过生产runtime入口的合成长路径回归。此修改不改变识别阈值或权重。
- 60秒运行中的100次Pose观测为53次`NO_POSE`、47次`OK`；左腕可靠19次、右腕0次。模型未检出姿态、未运行、采样跳过、错误和关闭现在分别显示原因。没有可靠手腕时不会为了发出问题而伪造互动证据。
- 106条瓶类候选记录里，45对框的IoU约0.412–0.492；旧`>=0.4`规则将双方全部否决，即使各自有`>=0.65`的独立同帧原始检测支持。现改为拒绝共享原始支持或`>=0.65`高度重叠的歧义；缺少原始支持时，原`>=0.4`保守规则仍保留。
- 同一Track跨检测来源的标签矛盾保留为`class_conflict`，只开放`question_only`，不把候选名称当作已经确认的类别。原始检测及历史记录不改。

查看预览中的当前诊断，而不是仅凭物体框存在推断应该提问：

| 状态或原因 | 含义及处理 |
| --- | --- |
| `POSE_NO_POSE`／`pose_ran_no_pose_detected` | Pose已执行但没有检出姿态；检查入镜、遮挡和机位，不能理解为没有人在场 |
| `NOT_RUN`／采样`SKIPPED` | 本帧未执行Pose；与模型执行后没有检出不同 |
| `ERROR`／`UNAVAILABLE`／`DISABLED` | 分别排查错误、模型不可用或配置关闭，不能作为空检测 |
| `NO_CURRENT_RELIABLE_WRIST` | 当前没有可信手腕，继续本地全画面检测；不强行提问 |
| `RAW_SUPPORT_AMBIGUOUS` | 原始检测支持或追踪几何仍有歧义，保留未知和原始结果 |
| `COLLECTING_STABLE_TRACK_EVIDENCE` | 尚在收集稳定来源和连续证据；等待不等于语音故障 |
| `READY_FOR_VOICE_WORKER_NOT_YET_SPOKEN` | 互动候选已就绪，但不能据此认定已经发声或用户已经听到 |

下一次短验收应逐步核对：当前源帧与目标是否正确；诊断是否从阻塞进入就绪；是否出现实际`recognizer.ask`审计；用户是否确实听到问题并回答；回答是否绑定当前目标；样本是否满足独立训练准入要求。某一步未出现，就保留该步未完成，不能把候选数量、界面高亮或`READY`替代真实问答。

修复组合已通过89项相关合成自动测试，没有为自动测试打开设备或调用API；数量不与旧回归相加。保存元数据的反事实重放仍待完成。即使重放能使候选通过，也不等于真人播放、收音和回答绑定已修好，更不能据此声称准确率提高。两次实际采集摘要保留在工程检查研究目录的对应`captures/run_*/capture_summary.json`，不覆盖原始证据或评分。

### 后续更新：证据窗口与已完成的元数据重放

上一段记录的是当时尚未重放的状态；随后已完成基于保存元数据的反事实资格扫描。0.5／1／2／3／5秒窗口分别产生356／322／263／217／168条候选记录，通过互动门控的记录数分别为1／1／0／0／0。唯一通过的是第93帧左手附近、本地标签为`bottle`的候选，使用第82至93帧、间隔2.047秒的可靠接触证据。候选记录数不等于独立物体或真实问句数，这些结果不证明真人已经听到问题，也不作为准确率。

研究`live`命令可以显式指定：

```text
--question-evidence-seconds 1
```

该研究入口默认1秒，允许0.5–30秒，B／C使用相同值；新`run_configuration.json`保留窗口及同臂参数。正常Camera入口原有5秒默认保持不变。窗口调整不取消至少两次观测、当前可靠手腕、重复接触／共同运动、来源绑定和实际展示回执要求，也不会修改旧试跑配置或原始结果。

诊断中的`actual_question_started=null`表示未知，不能写成`false`或把`READY`当成已播放。下一次真人验收仍须看到独立实际问句审计，并由用户确认确实听到、回答及答案绑定；目前只完成候选资格的工程重放。

### 第三、第四轮追加：按实际链路定位，不把候选当作问答

第三轮 `run_b2c13d32dba1` 为36个模型帧、101次候选、1次互动eligible（frame 122），用户仍未听到问题。该轮缺少后续UI／offer日志，合法源记录关联的离线复构不能证明生产语音已启动。第四轮 `run_be9c9de730c3` 为37个模型帧、125次候选、0次eligible；36条UI admission记录均无eligible binding，offer为 `NOT_ATTEMPTED`、worker未启动、无安全异常。因此第四轮卡在互动门控，第三轮后段原因仍未确定，不能把两轮视为同因。

第三／第四轮独立审计位于：

- `data/Camera/comparison_exports/local_voice_diagnostic_da04b44e858e/`
- `data/Camera/comparison_exports/local_voice_diagnostic_258d6adc6569/`

用户仍未听到问题；没有新增真实回答、训练或识别准确率结果。历史capture和报告不改写。

### 新增受限粗手部context开关与短验收

默认启用 `--voice-coarse-hand-context`。此实验仍要求可靠同侧腕和肘，左17／19／21或右18／20／22三个Pose粗手部点全部可信、在当前ROI内、与腕和彼此的距离受前臂／画面对角线尺度约束，并由同一点对同一连续目标提供重复投影。它不使用虚构掌心，不表示真实握持，不自动认证类别或训练框；缺少这些条件时仍按原腕点／共同运动规则判断。

沿用本手册已经准备且含 `desk_dev` 环境的 `$studyPlan`，下一次本地短检查可运行：

```powershell
py -3.12 -X utf8 -u -B scripts/run_camera_ai_value_study.py live --plan $studyPlan --environment desk_dev --capture-group coarse_hand_voice_check_1 --round-number 1 --round-seconds 45 --max-wall-seconds 180 --action-profile local-question-check --question-evidence-seconds 1 --voice-coarse-hand-context --local-voice-feedback --execute
```

此命令不附云端授权、不保存训练图片、不自动训练；C保持未执行。若明确需要保存本地视频／原图对照，再单独加入 `--record-video --save-review-frames`。如果计划中没有 `desk_dev`，应使用其已声明的development环境名，不在已有计划上偷偷修改环境角色。

对照旧门控时，用同一配置将 `--voice-coarse-hand-context` 换为 `--no-voice-coarse-hand-context`，并换新的capture group；两次真人录制不是逐像素同帧实验。严格同帧规则差异应使用已保存元数据离线复算。第四轮已有复算为125候选／0 eligible到125候选／1 eligible（frame 121、点19），背景通过仍为0；这不构成真实问答或准确率成绩。

实时检查中先让同一物品与背景同类物体错开，肩膀、肘、腕和手尽量入镜；不要为了听到问题而取消可靠性规则。若进入 `repeated_coarse_hand_landmark_projection`，继续查看以下独立证据：

| 位置 | 必须区分的记录 |
| --- | --- |
| 当前源与UI | `voice_ui_admission` 的session／frame、`source_age_seconds`、`suppression_reasons` |
| 互动与绑定 | `gate_eligible_count`、`binding_count`、`eligible_binding_count`；二维投影不是握持真值 |
| 提交与后台 | `last_offer`、`pending_questions`、`worker_running`、安全异常码、可获得的worker结果 |
| 真正问答 | 独立实际问句审计、用户确认听到和回答、答案绑定当前track／generation |
| 学习准入 | 已授权的图片保存、框质量与连续证据、用户标签来源；不等同自动训练 |

UI源帧过期、没有互动或绑定失效时应保留明确抑制原因，不能无条件延长时效以采纳旧目标。`actual_question_started=null`仍表示未知，不因显示READY或worker有任务就改成“已听到”。目前新增规则只通过合成测试和元数据反事实复算，尚未完成真人发声／收音／回答绑定验收，也没有新增API、训练或准确率提升证据。

可重复运行新增的三个生产长度身份端到端合成测试：

```powershell
py -3.12 -X utf8 -B -m unittest tests.test_local_user_voice_end_to_end
```

测试使用实际runtime／SQLite／门控／worker及回执流程，但底层recognizer和原生显示为替身，不打开设备、不合成或播放声音、不调用API、不训练；通过不能替代上述真人验收。

### 第五轮追加：已发问不等于回答已保存

第五轮 `run_8d7da6c82568` 有1次实际ask审计，用户确认听到并回答；反馈却为 `context_unavailable`，SQLite的15条记录全部仍是 `LOCAL_CANDIDATE`，corrections为0。ASR是否正确识别这句话目前未知，不能称已完成用户标签写入或训练。

本次发现的是候选生命周期问题：frame 131发问后，原track／generation在137、143、148仍连续；137的置信度约0.91005，使旧候选逻辑把“不需再发新问题”误当作“现有对话目标失效”。155才真正丢失目标。新增 `retain_dialogue` 只对已ACK／asked且有existing record的同一目标保留当前绑定，仍核对来源、raw支持、画质、唯一身份和外观；置信度跨过0.90不会重新发问，也不会创建新的source proposal。身份、generation、外观、时间间隔或来源失效时仍取消。没有新增 `SOURCE_ONLY`，没有放宽跟踪或可靠性阈值。

下一次只做这个缺陷的短验收：保持同一水瓶与背景同类物品错开，听到问题后正常回答，并让物品在回答结束前保持大致静止。此安排用于隔离“置信度变化导致错误取消”，不是跨环境准确率试验，也不能证明物体旋转或替换后应继续复用。

验收必须分别保留：实际ask次数、用户是否听到并回答、可用ASR结果／状态、worker最终反馈、corrections及 `USER_CONFIRMED` 数量、原source和当前track／generation、下一帧effective输出来源。只有明确类别答案真正写入、下一帧采用且raw不变，才可把“问答→记忆复用”标为通过；只听到问题仍不足。类别确认不验证边框，不自动令样本可训练。

当前本地RAM学习历史最多32次观测，随帧更新；不要继续假定“回答超过3秒就一定过期”。具体失败仍要检查来源／身份／间隔及历史保留边界。本轮证据包为 `data/Camera/comparison_exports/voice_evidence_a687a081f099/`，有两段无声视频和4对PNG，18份复制工件SHA核验通过；无音轨意味着不能用视频判断ASR正确性。

复核保活与安全失效机制的合成命令：

```powershell
py -3.12 -X utf8 -B -m unittest tests.test_local_user_voice_end_to_end tests.test_local_question_fallback tests.test_local_verified_feedback_bridge -v
```

最新联合运行39项通过（8.820秒），其中端到端文件为6个测试方法，含延迟返回时0.89→0.96的同目标正例和4种真实失效负例。此前55项聚焦回归与381项／44.077秒回归也分别通过，各组有重叠，不相加为单一总数。全部使用合成输入，没有设备、音频、API或训练；保活修复的真人记忆验收仍待完成。


## 第七轮由参与者作废：未看到窗口、没有拿物品

用户确认 `run_95045aa2f2c2`／`local_user_voice_check_20261209_07` 开始时未看到窗口或提示，也未拿物品。本轮从参与者实验结果中排除，不得当作手持物品漏检、自动提问失败或新规则回归失败的证据；也不得把‘没有拿东西’转换成整幅画面无物体的Ground Truth。原始机器日志和截图仅作诊断留存，历史summary未回填成功或改写。

按用户明确要求，已核对绝对路径及哈希后，删除两份源AVI与两份短路径导出AVI，共4个文件、92,071,648 bytes。其他轮次视频未动；本轮8张导出PNG及日志保留。`trial_validity.json`、导出包 `video_deletion_receipt_d6ef0fe02fe6.json` 和研究记录中的追加 `participant_trial_invalidated` note保存说明。原先单图查看请求随本轮作废撤回，未查看或上传该原图。

开始控制以窗口显示后用户按 Enter／空格确认作为动作计时与录制起点，不能把 `imshow` 调用当作用户已经看到窗口；此次未自动重开摄像头或语音。

启动确认保护已实现：默认先显示“准备就绪，尚未开始”，用户在窗口内按 Enter／空格后才开启动作计时、已获准的视频录制、正式采样及问答。确认前仅做RAM预览和模型预热；按Q取消或等待超时记为 `NOT_STARTED`，不生成正式帧或媒体。按键前及同一计时刻度的缓存帧不会混入正式记录。

无人值守工程检查需显式使用 `--no-preview --no-participant-start-confirmation`，只允许standard工程流程，不启用语音或训练采图，也不当作真人动作验收。此修改与作废评价、预算保护联合74项模拟测试通过；未重新打开设备或启动新实验。真实日志复核确认本轮25帧已退出实验性能分母，原始审计链及实际事件不删除。

### 追加审计：旧12:19三轮确实执行过一次训练，但未采用新候选

以下为已保存JSON和权重文件的只读查证，不启动训练、不修改旧结果。实验前缀为 `data/Camera/cameraActivityDataCollection/verification/learning/closed_loop/experiments/experiment_20261209T121939Z_20946061f1/`。

- [第1轮](../data/Camera/cameraActivityDataCollection/verification/learning/closed_loop/experiments/experiment_20261209T121939Z_20946061f1/round_01_3a601a9d/learning_cycle_status.json)：无新合格样本，训练SKIPPED。
- [第2轮](../data/Camera/cameraActivityDataCollection/verification/learning/closed_loop/experiments/experiment_20261209T121939Z_20946061f1/round_02_369fe606/learning_cycle_status.json)：新增2条AI_PSEUDO_LABEL、0条新人工完整帧；混合数据集8张（train5／val1／test2），真实训练3 epochs。候选清单为 [TRAINING_COMPLETED_NOT_DEPLOYED](../data/Camera/cameraActivityDataCollection/verification/learning/closed_loop/experiments/experiment_20261209T121939Z_20946061f1/learning/boundary_round_02_369fe606_cac83dcb30/models/candidate_20261209T122420Z_adc0069dd0/candidate_manifest.json)。训练完成，开发验证未证实改善而REJECTED，不是训练进程失败。
- [第3轮](../data/Camera/cameraActivityDataCollection/verification/learning/closed_loop/experiments/experiment_20261209T121939Z_20946061f1/round_03_26042e30/learning_cycle_status.json)：无新增合格样本，训练SKIPPED。三轮均未采用新权重。

固定V0 SHA为 `401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7`；三轮增强侧before／after均为既有V1 `adfa19dc0830370bac6a4317a31d7763265f8c5a6bc905e9aafe7c26f282f844`。第2轮产生但未采用的V2为 `1c1adf1d237ad431e749af82b6ebb815d79ca04032ba6c689b7d946b5f9fdcc8`。

[新V2对V0实测](../data/Camera/cameraActivityDataCollection/verification/learning/closed_loop/experiments/experiment_20261209T121939Z_20946061f1/round_02_369fe606/validation/candidate_evaluation_2026-12-09T122440_043Z_06a223af/summary.json)与[既有V1对V0实测](../data/Camera/cameraActivityDataCollection/verification/learning/closed_loop/experiments/experiment_20261209T121939Z_20946061f1/round_02_369fe606/validation/candidate_evaluation_2026-12-09T122447_411Z_2d69b135/summary.json)使用完全相同的两张旧DroidCam人工参考：session `4edf54c7725247aabad758e0744bc4f8`、frame11／20，源哈希及truth_classes一致。V0、V1、V2三者均TP6、FP7、FN13，Precision46.15%、Recall31.58%、F1 37.50%。

这不是“所有三轮都从未训练”，也不是“每轮训练后采用新模型、差距越来越大”。验证JSON明确development_exposed=true、final_acceptance_eligible=false、physical_environment_independence_verified=false；没有逐轮对同一独立留出标签作完整评价，不能把这两张反复使用的开发图称为跨环境独立测试或80%验收。
