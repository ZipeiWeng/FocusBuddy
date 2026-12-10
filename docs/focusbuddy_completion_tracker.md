# FocusBuddy 课程完成与验收跟踪

初始审计日期：2026年12月9日，Europe/London。

本表用于按SIOT课程最高评分档要求推进工作，记录尚缺的实现、实验和交付证据。它不是评分承诺，也不以单元测试数量代替真实系统表现。更新每一项时应同时写入实际工件与验证结果，不能仅将状态改成“完成”。

## 状态和完成边界

- **已实现**：有可检查的代码和接口；尚不等于实机验证。
- **模拟通过**：使用合成数据、Mock、临时数据库或训练替身验证流程。
- **已有实测**：保留真实来源、运行配置及结果；结论只覆盖实际测试范围。
- **独立验收**：冻结后的新采样、完整人工参考和预声明评价规则通过检查。
- **进行中／待补证据**：仍有必要工作，不得写成已验收。

课程依据为用户提供的CourseworkOutline v1.2第1–3页，以及Lecture4、5、7。课程强调适当、正确且有技术深度的系统、分析、集成与报告；没有要求必须使用云端大模型。当前研究的主问题与方法见[云端视觉复核价值研究](camera_ai_value_study.md)。

| 评分维度 | 权重 | 应优先补齐的证明 |
| --- | ---: | --- |
| 技术设置与信号处理的正确、适当和深度 | 40% | 真实采样与时间序列分析、特征／缺失处理、相关或融合、受控对照与有效指标 |
| 软硬件集成的复杂度与正确性 | 10% | 摄像头、电脑、手机及自然交互的真实端到端运行；接口失效和恢复 |
| 对场景解决方案的适当性与深度 | 20% | 用户需求、实际效用、用户负担，以及为何保留或删除视觉AI的证据 |
| 报告的适当性与深度 | 30% | 清楚的设计、开发、实验、结果、失败与反思，附可访问的代码／数据／演示和可复现方法 |

## 课程要求与证据矩阵

| 项目 | 完成时需要的证据 | 初始审计状态与现有工件 | 下一步 |
| --- | --- | --- | --- |
| 用户需求与研究问题 | 明确对象、使用场景、可接受的错误、响应时间、打断、费用和隐私需求；将需求映射到指标 | 已有AI价值研究与日志，尚缺一份冻结的具体试验规格 | 固定类别出现口径、响应期限、提问／用户时间预算和A／B／C比较条件 |
| 至少两类异构时间序列 | 真实数据、采样／事件定义、时间字段、覆盖时间、缺口及数据量理由 | 已有PC、Browser、Phone、Camera模块和真实文件；9份主CSV的元数据审计已完成，尚未证明约一周的有效覆盖 | 依据下方可复现审计补同步／长期证据；区分文件日期跨度、观测包络与连续采样。较小数据量的合理性按课程脚注说明，必要时与课程方讨论 |
| 自动采样、通信与存储 | 可重复启动命令、协议／架构图、UTC来源说明、异常处理、真实写入核对 | 已实现。PC／Browser共同CSV；Phone接收；Camera原始视觉观测。见[数据记录](camera_data_logging.md)与README | 做一段同步真实采集，记录实际采样间隔、来源延迟、断流与恢复；不改写旧记录 |
| 时间序列分析 | 有时间轴、采样间隔／缺失图、必要统计或特征及其解释 | Camera Motion等特征已实现；新增全系统主CSV时间元数据统计、间隔分位数及UTC分箱，尚缺最终图表与实际相关分析 | 使用审计聚合生成覆盖与观测间隔图；Phone／Browser事件流不能当固定频率采样，也不能把无事件等同于未使用 |
| 跨源相关或融合 | 至少一个有意义、时间对齐的异构数据案例，说明冲突、缺失与不能推断的内容 | 存储整合已有；Camera文档明确将最终多源任务判断留给未来，目前未见正式端到端融合验收 | 先完成同步对齐及可解释的相关分析／交互案例；勿从物体类别直接推断ON_TASK／OFF_TASK |
| A 冻结本地基线 | 不读取增强记忆或标签的固定模型、配置与SHA；同源输入 | 已有不可变V0清单；原始权重未被既有候选训练覆盖 | 每次实验核对模型、ROI、阈值和来源身份，保留实际原始输出 |
| B 无云端视觉的用户学习 | 真正独立的本地跟踪、自然问答、User来源样本、批量训练、验证和回退；0视觉上传 | 底层Local／User样本接口与模拟测试已有；正式入口解耦正在实现 | 独立Local/User模式端到端验证；Mock继续不得进入真实训练 |
| 完全漏检和高置信误判 | 用户能指认／补框；标签和像素唯一绑定；主动纠错／抽查可覆盖阈值盲点 | 目前自动本地提问依赖真实检测框与连续目标，完全漏检仍是缺口 | 增加可审核的指认路径，不能将整个Hand ROI当物品真值框；保留未能定位的UNKNOWN |
| C 可选视觉AI增强 | 与B同条件、独立记忆与权重；真实费用／次数授权；来源和失败完整记录 | 已有异步AI、缓存、预算和整图复核；旧实测不构成C−B对照 | 在相同用户负担和训练预算下测C−B；没有实际执行时不得填真实模型结果 |
| 自然语音可靠性 | 实时当前目标、真实显示回执、提问和回答事件；中文／英文、拒答、听错和恢复实测 | 组件与模拟链已测；既有实测多次没有实际提问，新流程尚待真实端到端验证 | 先免费本地检查，再做B的真实互动；区分视觉候选、展示、TTS、ASR和用户回答各阶段失败 |
| 真实模型学习增益 | 合格图像／类别／框、训练版本与验证结果；关闭云端、语音纠正及记忆后独测权重 | 已有一个真实V1小样本pilot，未部署、未证明改善；并非从未训练过 | 新样本分组、保护原有类别、批量训练；候选验证不改善则保留原版，不能强行部署 |
| 独立识别评价 | 未参与训练／调参的完整人工参考；类别P／R／F1、UNKNOWN、关键类及新环境结果 | 旧开发资料丰富；最新已检查registry为16张development、0张最终留出测试，环境未知 | 冻结新协议和候选后采集真正新环境；旧资料不能重新命名为独立最终测试 |
| 系统性能与可靠性 | 端到端首次正确答案延迟及期限成功率、P50／P95、可用性、超时、实际FPS、掉帧、恢复 | 已有真实API延迟、媒体来源核查及模拟故障处理；未形成完整A／B／C性能表 | 将本地、问答和AI异步阶段分别计时；失败保留在分母，不能用事后离线答案补写实时表现 |
| 复杂度、效率与扩展性 | CPU／内存、带宽／请求数、存储增长、并发或多用户估算及依据 | 预算、队列和内存上限已有；缺少统一实测／合理扩展分析 | 做固定负载的本地资源测量，并将测量与外推分开；记录隐私和用户成本 |
| 安全、隐私与数据来源 | 图像／音频／训练授权分开；密钥安全；来源和标签层级；保留／删除策略；分享数据脱敏 | 已有显式opt-in、预算防重放、私有数据ignore与标签分层接口 | 核对最终演示／分享包只含获准内容或合成样例，不自动上传原视频、行为记录或密钥 |
| 可复现代码与数据 | 固定环境／依赖／命令、配置、工件SHA、可访问链接和安全示例数据 | 现有代码、测试、日志、CSV示例与冻结工具可复用；尚未核实最终外部访问 | 整理独立复现入口及清单，由用户核对共享权限；不自动commit、push或发布 |
| 最终课程报告 | 封面、最多6页主文、至少10pt、参考资料与附录分开；方法、结果、失败、限制和复现 | 工作区可检查范围内尚未识别最终PDF／DOCX报告；封面CID与最终外部链接待用户提供／核对 | 先形成证据驱动的报告草稿，结果未完成时明确留空；最后渲染核对页数、字体与引用，不编造身份或可访问链接 |
| 最终演示 | 最长5分钟的课程演示，涵盖系统、真实交互、结果及限制；链接可访问 | 有许多测试视频，但不等同于完成课程演示 | 编写脚本与镜头清单，再按实际运行录制；保留失败说明，不能以离线截图冒充实时效果 |

## 主数据目录的实际覆盖快照

本次只统计文件名、行数和时间列，没有分析或输出App名、浏览器标题、聊天内容或画面。下表是当前主采集目录，既有Camera实验还有单独的运行目录。时间包络表示最早到最晚时间，**不证明其中连续采样，也不能相加成持续工作时长**。

| 主目录文件 | 行数 | 时间字段 | UTC时间包络 |
| --- | ---: | --- | --- |
| `data/PC/activityTimeline/activity_timeline_2026-11-08.csv` | 187 | `timestamp_utc` | 11月8日10:48:51–13:14:03 |
| `data/PC/activityTimeline/activity_timeline_2026-11-09.csv` | 296 | `timestamp_utc` | 11月9日01:51:11–12:36:35 |
| `data/Phone/phoneAppActivityDataCollection/phone_activity_2026-11-09.csv` | 23 | `received_at_utc` | 11月9日12:54:43–13:51:44 |
| `data/Phone/phoneAppActivityDataCollection/phone_activity_2026-11-10.csv` | 209 | `received_at_utc` | 11月10日08:10:31–12:20:56 |
| `data/Phone/phoneAppActivityDataCollection/phone_activity_2026-11-16.csv` | 48 | `received_at_utc` | 11月16日15:59:03–17:03:25 |
| `data/Phone/phoneAppActivityDataCollection/phone_activity_2026-11-17.csv` | 760 | `received_at_utc` | 11月17日01:03:56–14:24:30 |
| `data/Camera/cameraActivityDataCollection/camera_motion_2026-12-07.csv` | 1380 | `observed_at_utc` | 12月7日05:08:41–06:52:44 |
| `data/Camera/cameraActivityDataCollection/camera_observations_v3_2026-12-07.csv` | 1567 | `timestamp_utc` | 12月7日11:40:34–12:07:20 |
| `data/Camera/cameraActivityDataCollection/camera_observations_v4_2026-12-07.csv` | 691 | `timestamp_utc` | 12月7日15:32:57–16:50:02 |

上述行的时间字段均可解析且带时区。PC与Phone虽然都有11月9日文件，但这两份文件的时间包络不重合；当前主目录也没有同日Camera／PC／Phone同步资料。`data/PC/OldDataBackups/`有10份CSV，其带日期文件仍为11月8–9日；未将备份副本重复计为新增采样。不能仅用这些文件证明已完成三源实时融合或约一周有效覆盖。

## 可复现采样覆盖审计

新增只读入口`python scripts/audit_sensing_coverage.py`，仅接收明确列出的CSV，不自动扫描目录、不启动采集器、不接触设备或API。只分析时间字段、允许列表内的来源和摄像头状态；不导出App、窗口标题、URL、原始行为行或画面。输入读取前后及输出前均核对SHA；原表头和旧文件不修改。Phone旧3／4列、旧Camera的`observed_at_utc`及当前`timestamp_utc`可识别；无法识别的表头记录不支持，不猜测私人字段。相同内容副本仅在聚合中计一次。

已核对的真实运行工件：`data/Camera/comparison_exports/coverage_audit_20261209T165203Z_cff8b1e927d1/`，包含`audit.json`、`file_summary.csv`、`source_summary.csv`、`bin_observations.csv`、`source_cooccurrence.csv`和`report_zh.md`。这是9份真实主CSV的元数据审计，测试本身另外使用合成数据；不是新采集实验，也没有评估私人行为内容。

| 验收项 | 实际证据 | 状态 | 下一步 |
| --- | --- | --- | --- |
| 来源独立统计 | 从PC共CSV拆出PC 78行、Browser 405行；Phone 1040行；Camera 3638行，所有5161行UTC有效 | 真实文件只读通过 | 延长真实数据覆盖，不能把Browser与PC共用文件误当同一来源 |
| 采样／事件与缺失处理 | PC／Camera按采样记录解释；Phone／Browser按事件解释；报告P50／P95／最大观测间隔，不推断活动时长或掉线 | 13项合成测试通过；真实聚合通过 | 记录未来采集的计划频率和运行区段，才可解释预期漏采 |
| 同步证据边界 | 预声明60秒UTC分箱：PC／Browser有1个共现分箱；PC／Phone及Camera／其他源均为0；共同包络不作为同步证明 | 真实测得，仅元数据 | 安排新同步采集与具体相关／融合任务，不以1个分箱声称融合完成 |
| 历史与隐私 | 逐文件SHA保持一致；输出仅JSON／聚合CSV／Markdown；模拟测试覆盖私密哨兵不泄露、旧CSV不可变及未指定文件不被扫描 | 已验证 | 最终分享前单独核对聚合的时间隐私和授权 |

重复运行命令（项目根目录，PowerShell；每次新建独立输出目录）：

```powershell
python scripts/audit_sensing_coverage.py --bin-seconds 60 `
  --pc data/PC/activityTimeline/activity_timeline_2026-11-08.csv `
  --pc data/PC/activityTimeline/activity_timeline_2026-11-09.csv `
  --phone data/Phone/phoneAppActivityDataCollection/phone_activity_2026-11-09.csv `
  --phone data/Phone/phoneAppActivityDataCollection/phone_activity_2026-11-10.csv `
  --phone data/Phone/phoneAppActivityDataCollection/phone_activity_2026-11-16.csv `
  --phone data/Phone/phoneAppActivityDataCollection/phone_activity_2026-11-17.csv `
  --camera data/Camera/cameraActivityDataCollection/camera_motion_2026-12-07.csv `
  --camera data/Camera/cameraActivityDataCollection/camera_observations_v3_2026-12-07.csv `
  --camera data/Camera/cameraActivityDataCollection/camera_observations_v4_2026-12-07.csv
python -m unittest tests.test_sensing_coverage_audit
```

实际执行使用本机Codex附带Python，13项测试通过。所有模式都不推断约一周连续监测、精确同步或任务行为；60秒分箱应在新实验前固定，不能事后挑选让重合变大的分箱冒充采样同步。当前主数据来源的UTC日期数分别是PC／Browser各2天、Phone 4天、Camera 1天，日期数也不等于全天监测。

## 可复用工件与适用范围

| 工件 | 路径与实际状态 | 可以用于什么 |
| --- | --- | --- |
| 冻结V0 | `data/Camera/model_versions/baseline/401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7/baseline_manifest.json` | 保留相同基线、校验原型；其模型文件SHA为目录中的完整摘要 |
| 真实V1候选 | `data/Camera/model_versions/candidates/candidate_20261209T080239Z_bf8a005823/candidate_manifest.json` | 状态`TRAINING_COMPLETED_NOT_DEPLOYED`，`accuracy_improvement_established=false`，原V0未改；可作为失败／局限证据和候选来源，不是已验证部署模型 |
| V1数据导出 | `data/Camera/cameraActivityDataCollection/verification/learning/training_exports/reviewed_dataset_52a3dda724b9/` | 共6帧，train／val／test为3／1／2；清单明确`development_only_not_unseen_generalisation`，物理环境独立性未验证 |
| V0／V1实测开发评价 | `data/Camera/comparison_exports/trained_candidates/candidate_evaluation_2026-12-09T081113_027Z_9b416436/report_zh.md` | 两帧类别出现口径：V0与V1均P=46.15%、R=31.58%、F1=37.50%，没有测得提升；不是跨环境验收 |
| 已完成旧人工参考 | `data/Camera/comparison_exports/live_review_completed_20261209T060430Z_ae84e0df/independent_ground_truth.json` | 8张已完成参考，可做开发核对；是否可训练必须由其purpose、来源和授权重新核验，不能同时冒充留出测试 |
| 既有训练框审核 | `data/Camera/cameraActivityDataCollection/verification/learning/training_pilots/quick_training_20261209T074928Z_0cd8171c/independent_ground_truth.json` | 4张`training_box_review`，`eligible_for_independent_test_evaluation=false`，仅符合其训练用途 |
| 旧来源登记与验收 | `data/Camera/cameraActivityDataCollection/verification/improvement_runs/improvement_20261208T230649Z_b396b97b/` | registry中16张全部development、2会话、环境ID均空；最近acceptance为`NOT_MET` |
| 最新真实Sol Max三轮 | `data/Camera/comparison_exports/sol61_max_trial_20261209T144748Z_464445a9/report_zh.md` | 296次同帧观测、3次约180秒超时、0有效AI／提问、训练跳过；可用于可靠性及失败分析，不是识别准确率0% |

旧验收协议采用逐物体IoU 0.50与每环境P／R≥0.80，并明确其指标来自先前工作假设。现在用户已选择“每帧出现哪些类别”的口径，必须形成新版本研究协议，不能将旧逐框验收规则与新类别集合百分比混用。80%／90%不是课程保证分数的阈值，也不能用已有开发图反复调参后宣布泛化达标。

## 执行顺序与退出条件

1. **P0 完成独立B入口。** Local/User来源与视觉云API解耦，模拟及本地端到端回归通过，清楚记录无视觉上传、无AI伪标签混入；补完全漏检的用户指认方法。
2. **P0 固定研究规格。** 冻结类别、初始模型、独立分支目录、响应及提问预算、采样和评价方法，明确主要差值为C−B。任何真实新增费用先确认具体范围。
3. **P1 真实B链检查。** 当前目标→自然问题→真实回答→明确标签→合格样本→批量候选训练→独立验证／拒绝或采用；每个阶段有事件和失败原因。先证明流程确实发生，再比较增益。
4. **P1 数据与同步证据。** 只统计必要元信息做覆盖审计，并安排至少两类异构源的同步采集和一个可解释相关／融合案例；记录缺口及数据量限制。
5. **P1 A／B／C实验。** 同源输入、相同初始条件与人工预算；真实结果和模拟结果分开。C未执行时，其效果不得填0或以Mock代替。
6. **P2 学习与泛化评价。** 关闭云端和记忆后评本地权重；冻结后取得未暴露新环境／新物品测试。没有达到目标则原样报告，并依据具体FP／FN改进；不承诺每轮单调提高。
7. **P2 系统特性。** 汇总质量、延迟、可用性、用户打断、资源、费用、扩展性、隐私及安全，给出保留或删除视觉AI的证据。
8. **P3 课程交付。** 将已完成证据形成≤6页主文和≤5分钟演示；核对图表、源代码／安全数据链接、引用、AI工具用途说明和用户本人判断。工作区或本地文件存在不等于外部阅卷者可访问。

只有证据矩阵中的必要项目完成、主要结论有真实数据支持、所有未达成项如实披露、报告和演示经过最终核对，才可称这次研究与课程交付完成。不能把“所有问题永久解决”作为可验证的工程结论，也不能为了结束任务删去失败结果或改变评价范围。

## 最新实施状态

已完成独立Local／User入口、B／C来源隔离、同源A／B／C实际运行代码、用户主动补漏框接口与轮间训练接口；相关回归通过。原ESP32实际7次YOLO正常、0断流、NO_POSE时全画面回退，检查未存图、未录影、未调用API、未训练。下一步仍是有人参与的B完整闭环，不能将连接检查升级为问答成功或准确率验收。

历史训练种子已逐帧审核：64帧库存中6帧合格、77框，3／1／2划分仍属开发数据；配置在`data/Camera/learning_seed_audits/audit_20261209T170247Z_a1c9b345/seed_selections.json`。新的正式测试不使用这些开发帧。

报告正文与演示脚本已有草稿；本地DRAFT PDF为`data/Camera/comparison_exports/coursework_draft_70e7a2fc4cef/focusbuddy_coursework_DRAFT.pdf`，1封面＋6主文＋1参考，主文最小10pt，逐页已检查；尚非可提交最终版本。用户已确认实际截止为12月10日16:00伦敦，CID及可访问外部链接待提供。详见[运行手册](camera_ai_value_runbook.md)。

## 12月9日真人问答工程排查增量

四次新ESP32本地试验均正常关闭并保存获准的本地录像和截图，用户均反馈未听到问题；不能因此标为问答成功。各轮结论必须分开：第一轮发现长模型路径被元数据长度限制拒绝；第二轮定位独立原始检测框被过宽重叠歧义规则排除；第三轮已有1次实际互动通过，但旧UI日志不足以定位其后段；第四轮125个候选、0次互动通过，新增36条UI审计明确未提交语音，主要仍是腕点与物品的关联条件。

当前已修复长路径兼容、原始支持关联及诊断；研究入口的候选稳定期可设1秒，B／C参数相同，正常Camera原先5秒默认保持。新的受限规则使用Pose本身已有的粗手部点，并要求同侧腕肘及三点可靠、尺度与ROI合格、同一测得点在同一目标上重复投影；它只支持提问，不证明握持、物品类别正确或训练标签合格。关闭新规则可使用`--no-voice-coarse-hand-context`。第四轮metadata复算的旧／新规则为125／0与125／1，只是反事实资格，不是新增真人问答或准确率。

实际证据见`data/Camera/comparison_exports/local_voice_diagnostic_9ad7a92d0d88/`、`local_voice_diagnostic_da04b44e858e/`及`local_voice_diagnostic_258d6adc6569/`。可复用纯metadata诊断脚本为`scripts/replay_local_question_diagnostics.py`。真实格式身份、长权重路径、SQLite、展示回执、问答worker与答案更新已有合成端到端回归；替身识别器不代表真实扬声器或麦克风验收。

当前报告草稿更新版为`data/Camera/comparison_exports/coursework_draft_7ffefedee30a/focusbuddy_coursework_DRAFT.pdf`，仍是DRAFT。下一项验收是新关系规则下的真人完整问答，随后才进入有独立标签的B／C收益比较和冻结后的新环境评价。新提议的云端实验费用尚未获批；当前排查没有新增API调用、真实训练或80%准确率证据。

## 第五轮与置信度保活修复增量

第五轮 `run_8d7da6c82568` 已记录1次实际ask，用户确认听到并回答；但最终反馈 `context_unavailable`，15条SQLite记录全部为 `LOCAL_CANDIDATE`，corrections为0。ASR内容正确性未知，问答写入／记忆复用仍未通过真人验收，不能把已发声升级为已训练或准确率提升。

同一目标在frame 131→148仍维持track／generation；137的置信度约0.91005触发旧 `_local` 的新提问资格排除，导致正在进行的对话绑定被清除，155才真正丢追踪。新 `retain_dialogue` 仅在已ACK／asked且existing record存在时维持同一唯一当前目标，保留raw支持、质量、外观和来源检查；不再需要新提问时不发新问、不生成新proposal，真正变化仍取消。没有实现SOURCE_ONLY，也没有降低追踪或Pose阈值。

| 当前检查项 | 状态及边界 |
| --- | --- |
| 真人发声与用户回应 | 已有1次ask及用户确认；ASR正确性未知 |
| 真人答案写入与下一帧复用 | 待保活修复后重新验收；第五轮未写入 |
| 延迟回答合成回归 | 6个方法约5.20秒通过；实际生产链路加底层识别器／显示替身，覆盖置信度跨阈值和4类身份失效 |
| 联合fallback／bridge复核 | 39项8.820秒通过；此前55项聚焦与381项44.077秒回归分别通过，不累计重叠数量 |
| 原始证据保留 | `data/Camera/comparison_exports/voice_evidence_a687a081f099/`：两段无声视频、4对PNG，18份复制工件SHA核验；没有音轨不能评ASR |
| 训练与准确率 | 本次无新增真实训练／准确率／泛化成绩；类别确认仍不验证边框 |

本地学习RAM历史当前最多保留32次观测并随帧更新，不再沿用“所有超过3秒的回答都会丢失”的笼统解释。下一步短真人检查中让同一物品在回答结束前保持大致静止，逐项确认实际问句、有效回答、原source绑定、`USER_CONFIRMED`／corrections与下一帧User输出；原始raw必须保持。该局部工程验收完成后，才能继续独立标签的B／C收益及新环境评价。


## 第七轮由参与者作废：未看到窗口、没有拿物品

用户确认 `run_95045aa2f2c2`／`local_user_voice_check_20261209_07` 开始时未看到窗口或提示，也未拿物品。本轮从参与者实验结果中排除，不得当作手持物品漏检、自动提问失败或新规则回归失败的证据；也不得把‘没有拿东西’转换成整幅画面无物体的Ground Truth。原始机器日志和截图仅作诊断留存，历史summary未回填成功或改写。

按用户明确要求，已核对绝对路径及哈希后，删除两份源AVI与两份短路径导出AVI，共4个文件、92,071,648 bytes。其他轮次视频未动；本轮8张导出PNG及日志保留。`trial_validity.json`、导出包 `video_deletion_receipt_d6ef0fe02fe6.json` 和研究记录中的追加 `participant_trial_invalidated` note保存说明。原先单图查看请求随本轮作废撤回，未查看或上传该原图。

开始控制以窗口显示后用户按 Enter／空格确认作为动作计时与录制起点，不能把 `imshow` 调用当作用户已经看到窗口；此次未自动重开摄像头或语音。

此保护已完成并通过74项联合模拟测试：确认前仅RAM预览／预热，确认后才有正式计时、录像、数据和问答；未开始即取消或超时明确记 `NOT_STARTED`。作废记录已进入评价排除逻辑，真实复核已排除本轮25帧。该修改尚未重新做人机实测，且没有新增相机／麦克风／API操作；下一次实测须重新准备并在窗口内按键开始。
