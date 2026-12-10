# FocusBuddy：现有结果与下一步总入口

课程撰写、演示和本地源文件从[按评分点整理的课程证据目录](focusbuddy_evidence_catalog_2026-12-10.md)进入。

2026年12月9日，Europe/London；仅汇总已保存证据，不启动API、设备或训练。工程通过、真实问答和独立准确率分开报告。

## 现在可以直接查看

| 内容 | 证据与结论 |
| --- | --- |
| 第8轮录像与白相机核对 | [第8轮录像和截图](../data/Camera/comparison_exports/voice_evidence_1ba277a771a5/README_zh.md)。Enter 确认后记录 33 帧。42 次候选均未通过提问条件。用户确认双手拿白色相机，A、B 在第 180 帧将它标成手机，C 本轮未执行。 |
| 确实听到提问的第5轮 | [录像与独立反馈](../data/Camera/comparison_exports/voice_evidence_a687a081f099/README_zh.md)：1次实际问句，用户听到并回答，但context_unavailable／applied=false；0纠正／User输出 |
| 第6轮及作废记录 | [第6轮](../data/Camera/comparison_exports/voice_evidence_6b7919c0cf3f/README_zh.md)有 0 次提问。用户确认[第7轮](../data/Camera/comparison_exports/voice_evidence_051a9d4d68c2/README_zh.md)未看到窗口、未拿物品，本轮已从实验统计排除并删除视频。 |
| 本地同帧重测 | [白相机和两张旧开发图](../data/Camera/comparison_exports/offline_candidate_quickcheck_32a1aa2a2259/report_zh.md)。80 类原模型和 91 类旧候选都缺相机类，也都把同一白相机标为手机。旧开发图指标相同，P 63.64%、R 36.84%、F1 46.67%，只适用于此次两张图和 640 输入配置。 |
| A冻结基线 | [基线清单](../data/Camera/model_versions/baseline/401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7/baseline_manifest.json)：YOLO26m，SHA `401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7`，不读取增强记忆 |
| B真实训练V1 | [V0／V1两帧开发对照](../data/Camera/comparison_exports/trained_candidates/candidate_evaluation_2026-12-09T081113_027Z_9b416436/report_zh.md)：6帧pilot确实训练过，但两者均P46.15%／R31.58%／F1 37.50%，各FP7／FN13；没有测到改善，非独立泛化 |
| C历史付费AI纠正 | [93候选评价](camera_ai_value_study.md)：正确44→53（47.31%→56.99%，+9.68个百分点），条件precision74.58%→68.83%，UNKNOWN34→16；回答更多也有更多错误，非整图／实时／跨环境准确率 |
| C历史付费实时试跑 | [Sol Max三轮报告](../data/Camera/comparison_exports/sol61_max_trial_20261209T144748Z_464445a9/report_zh.md)：296观察、3请求约180.1秒超时、0/3及时可用返回；这是延迟／可用性失败，不是分类准确率0% |
| 异构采样集成 | [Camera＋PC idle](../data/Camera/comparison_exports/sensing_alignment_20261209T171900Z_8ac09102aaaa/report_zh.md)：17次YOLO、13次有效PC样本、8/9个共有效2秒箱；Pose全部NO_POSE，非参加者动作／任务融合／一周覆盖验收 |
| 真人分心判断 | [12 月 10 日四源验收](focusbuddy_live_fusion_acceptance_2026-12-10.md)。同窗四源新鲜 3 次。另在自然浏览短测中，持续无关 5/5 窗得到预期判断，第三个连续合格窗产生一次提醒标志，未配置和恢复阶段无提醒。均为真实日志的本地回放。 |
| 课程 PDF 草稿 | [更新版 PDF](../data/Camera/comparison_exports/coursework_draft_70c9c8367b8f/focusbuddy_coursework_DRAFT.pdf)与[构建清单](../data/Camera/comparison_exports/coursework_draft_70c9c8367b8f/build_manifest.json)。正文 6 页，最小 10 pt，已逐页检查。封面信息与外部访问链接待补。 |
| 可解压复现的源码快照 | [源码ZIP](../data/Camera/comparison_exports/reproduction_bundle_352275598587/focusbuddy_source_review.zip)、[本地验证](../data/Camera/comparison_exports/reproduction_bundle_352275598587/local_verification.json)：395文件哈希核验、解压后8帧合成复现通过，0网络／模型调用；18:42快照，不自动包含之后修复 |

以上视频均为无声视觉凭据，用户听见／回答须看独立反馈；各轮媒体独立、原始文件不改写。现有结果尚不能声称B完整真人学习闭环、受控C−B增益或跨环境80%／90%。

## 旧人工标注可以复用，无需再次付费标注相同图

- [种子选择清单](../data/Camera/learning_seed_audits/audit_20261209T170247Z_a1c9b345/seed_selections.json)：旧ESP32 F01／F02／F03作train，手工框A作val，旧DroidCam F01／F02作test；`mirro`已映射`mirror`。这6张均已暴露开发，不能重新命名为最终留出集。
- [旧ESP32完整人工参考](../data/Camera/comparison_exports/live_review_20261208T144602Z_69570d48/confirmed_reviews/chat_20261208T222806Z_9c23e19e/human_references.json)与[旧DroidCam完整人工参考](../data/Camera/comparison_exports/live_review_completed_20261209T060430Z_ae84e0df/human_references.json)可用于开发重放／错误分析，按来源、哈希及既有分组保持隔离。
- 已训练候选位于 `data/Camera/model_versions/candidates/candidate_20261209T080239Z_bf8a005823/fit/weights/best.pt`；其评价明确development_exposed、final_acceptance_eligible=false。数据库标签更新不等于模型权重已更新。
- [正式97类／三环境A/B/C计划](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_fb3ea4c9af814f15/plan.json)与[工程检查计划](../data/Camera/cameraActivityDataCollection/ai_value_engineering_checks/studies/ai_value_bcecae7b91f04071/plan.json)分开；新计划中C的8次／US$0.20提案没有获得授权，也未执行。旧C结果不能冒充这份新协议的结果。

## 下一份完整“识别增益”结论必须通过的两道实验关卡

1. **B真人闭环证据。** 当前目标上实际提问、有效回答、正确frame／track／generation绑定、USER_CONFIRMED写入、下一帧User复用及合格样本准入都须留下实机证据。已有第5轮只证明发声；之后没有触发的测试不能代替回答链验收。图片或框不合格时明确拒绝，不强行训练。
2. **独立完整比较参考。** 冻结模型与配置后，对未参与训练／调参的新时段、物品／环境，由用户核对类别和漏检；同一批源帧比较A、B、获准实际执行的C及训练后的纯本地权重，匹配问答／训练预算。没有独立标签或C未执行就留空，不用旧AI标签当新真值。

这两道是实验结论关卡，不等于课程全部完成。提交前还要核对[作者／CID、共享权限和≤5分钟演示](coursework_demo_plan.md)，并用最终证据／代码刷新PDF和ZIP；[课程完成矩阵](focusbuddy_completion_tracker.md)继续记录长期采样、跨源实例和其他交付要求。

## 本次集中验证

识别、预算、各分支记录、回答绑定和入库等相关回归共 347 项通过。修复了同时运行时的麦克风竞争，当前只有通过提问条件的分支可启动新问句，准备或回答中的分支持有麦克风。实时模块另有 30 项测试通过。真人第 8 轮的失败仍是缺少可靠候选，麦克风修复不会提高相机识别类别数。

第 8 轮的四张原图已进入[本地人工核对](../data/Camera/cameraActivityDataCollection/ai_value_engineering_checks/studies/ai_value_bcecae7b91f04071/human_reviews/review_ab80578036e4/review_manifest.json)。18 个候选中已录入用户确认的第 180 帧「手机改为相机」。这次录入只覆盖一个物体，尚未确认边框或补齐整图类别。

找到 5 张既有的含相机人工框的图，依次通过现有导出检查时均被拒绝。原因包括待确认的框及缺少忽略规则的遮挡区域。部分图来自同一拍摄组，后续补审也需保持组间训练／验证隔离。相机类别训练仍缺可通过检查的标注图。现有权重保持原样。

## 后续实测补充：真实云端返回与独立英文单词重试

本节更新前述“新C提案未授权／未执行”的准备时快照：本日后续已获得该轮明确授权并实际执行；旧历史C试验仍不冒充新协议结果。

- [真实云端＋英文检查证据](../data/Camera/comparison_exports/voice_evidence_ea054301b2f1/README_zh.md)：run_7e40c5be4e55，52模型帧／90.39秒新鲜画面。8次gpt-6-luna／none请求均有真实网络返回，6 confirmed_candidate／2 ambiguous；API耗时中位3.352秒、最大5.257秒，本地usage估算US$0.0025618。实验8次调用硬上限已达，新增请求停止，金额上限未达到。结果状态不是正确率，费用不是服务商账单。
- C实际有效输出为9次ai与179次ai_cache，均为重复观测数；57条AI标签保留为PSEUDO_LABEL、没有用户纠正或训练。未提供本轮完整人工参考，因此不能声称188件物品正确、C−B提高多少或达到80%。同轮V辅助检查的信心仅0.03885，无可用类别；自动问句事件为0。
- [独立英文词重试证据](../data/Camera/comparison_exports/voice_evidence_8822ec56c719/README_zh.md)：run_14e8af8f17c1，手动按V后实际识别camera，confidence0.929919；用户独立确认听到英文问题并说camera。仍为context_only、automatic_question=false、label_eligible=false、memory_written=false，不是自动提问／训练闭环。本轮视觉API为0；不能将该词回填成上一云端8帧的真值。
- 原云端实验双视频与4对截图保存完整。ASR重试原视频完整，但同屏录像因画布尺寸变化仅保留前7.9秒，明确命名comparison_partial.avi并保留失败manifest；不能称其同屏录像完整。两个实验的源／副本／源SHA、反馈、成本和分母分开保存。

本节仅汇总已落盘工件，没有追加云端请求。真人自动回答绑定／采纳／下一帧复用与独立完整A/B/C参考仍需各自证据；手动英文词识别成功和真实云端返回已成为新证据，不再列为从未发生。

自动提问排查发现，已取消且不可再次入队的候选仍可能独占发声资格。现已按当前有效且可入队的目标分配发声资格，新问题仍要求 2 秒内的画面，已入队的问题按原有最多 3 秒的生命周期检查同一目标。实时对照的字幕区固定高度，直接回答常见物品名也纳入英文听写语法。语音、录像和预算相关离线回归 105 项通过。修复后的真人自动问答与真实 C 同轮结果待验证。

## 仅按费用控制的真实同屏问答

- [60 秒录像及确认](../data/Camera/comparison_exports/voice_evidence_fc5c97280191/README_zh.md)。共享费用计划的首段采集有 61 个同帧观测与 10 次真实 GPT‑6 Luna 返回。B 实际自动问了一次，测试者确认听见并回答。当次目标在 frame 273 因一次检测缺口失去原跟踪 ID，之后在相近位置出现新的 ID。回答被拒绝绑定，两个 ID 没有被合并。C 同时真实运行，实际提问归 B。
- [45 秒稳定姿势补测](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_bde8c1c90c0a4c53/captures/run_4f73f3ab2bfe/capture_summary.json)。54 个同帧观测，9 次真实返回，自动问句 0 次。视觉关系门控通过的 8 次观察均指向同一桌子候选，没有获得可提问的该帧绑定。录像、原始视频和 4 对截图在该独立运行目录。
- 两段合计 19 次真实返回，本地用量估算 US$0.0059462，共享费用上限 US$0.06，未触顶。两段均为第一轮工程验收，未采纳反馈标签和训练新权重。三轮学习曲线、独立分类指标及换环境验收留空。

## 正式第 1 轮

- [90 秒同屏对照与截图](../data/Camera/comparison_exports/voice_evidence_612c49880d95/README_zh.md)。83 个模型观测帧，23 次真实云端返回，估算 US$0.0071335。共享预算累计 42 次、US$0.0130797。自动提问与回答事件均为 0。
- 首张人工整帧补审保留了相机等物体的遮挡标签，原图未通过整帧训练准入。随后补采 15 秒本地近景，从人工确认的 frame 132 取不与遮挡区域相交的原像素裁剪。裁剪保留了相机等 5 个已复核框，原图及其标注留存。补采、入库、训练和验证没有产生新的 API 请求。
- [首轮 C 训练结果](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_bde8c1c90c0a4c53/arms/C/training/study_batches/boundary_study_C_4ed423ea1262492fa44e32ca41bbcd13_b5cf3f4355/outcome.json)。1 张新增人工近景与 6 张旧种子组成 train 4、val 1、test 2 的数据集，实际完成 3 epochs。旧两张开发测试图的原版、候选类别 F1 均为 37.50%，候选权重保留，采用检查未通过。A 权重未改变，B 这轮无训练准入样本。
- [相机类别专项检查](../data/Camera/comparison_exports/round_one_camera_presence_b8da4160967c/report_zh.md)。另取 3 张人工确认相机可见和 3 张人工确认无相机的历史原图，均来自未参与本候选训练的会话。原版和候选各漏掉 3 张相机图，各有 0 张无相机图误报。此为专项开发观察，未建立相机改善或跨环境增益。

## 正式第 2 轮

- [同屏录像、原视频与四组截图](../data/Camera/comparison_exports/voice_evidence_7983a26994af/README_zh.md)。依次提供正面、斜侧、近景及较远距离提示。90.265 秒新鲜画面、130 个模型采样、0 个采集失败包。18 次真实 GPT‑6 Luna 请求均返回，本轮估算 US$0.00565，累计 60 次、US$0.0187297，共享上限 US$0.06。自动英文提问、回答及回答采纳均为 0。
- [第 2 轮 C 训练记录](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_bde8c1c90c0a4c53/arms/C/training/study_batches/boundary_study_C_7ebeabb7f38149b1af92ba85436d837e_1916dc719d/outcome.json)。采后加入用户确认的一张相机近景裁剪，以及本轮通过准入的一张 `box` AI 伪标签裁剪。保留第 1 轮人工近景和旧种子，形成 train 6、val 1、test 2。第 1 轮权重未通过采用检查，第 2 轮仍从原版初始化并完成 3 个 epoch。两张旧开发图上原版和两轮候选的类别 F1 均为 37.50%。第 2 轮候选未通过采用检查。B 本轮无准入样本。
- [同一组六张历史原图的相机专项对照](../data/Camera/comparison_exports/round_two_camera_presence_cd4e6294a6dc/report_zh.md)。原版及两轮候选均漏掉 3 张相机图，在 3 张无相机图上均未误报。专项帧来自与这两轮候选训练隔离的历史会话，已用于开发。跨环境识别效果、真人问答训练闭环及三轮学习曲线仍待验证。

第 2 轮训练集有两个 `camera` 框，训练时的验证集和旧的两图开发测试集均没有该类。第 3 轮补采时应按拍摄段区分训练和测试。训练组覆盖不同角度、物体大小及部分遮挡，测试组在另一处布置中同时包含相机、容易混淆的手机等物品，并保留有相机和无相机的图。用同一批人工参考复测冻结原版和三轮候选，单独报告相机召回、相机误报和全类别分数。实时云端纠正及语音反馈另按事件记录。

## 第 2 轮后更新：自动提问与类别评分

- 第 2 轮 Pose 返回 130 次 OK。41 帧有多个人体候选而标为场景歧义，另 77 帧无可靠手腕。左腕 12 帧可靠，右腕 0 帧可靠。B 的 157 条和 C 的 319 条候选观测均未进入语音队列。问句、回答、入库分别按真实事件计数。
- 新规则增加仅用于提问的手部点簇证据。如果同侧手腕和三个手部点各自可见、只因臂链缺失而未用于 Pose 分析，则要求同一物品追踪中的至少两帧由同一组点支持。保留多人歧义、遮挡、换物、画面来源和发问前显示绑定的检查。用户有效回答可更新类别，边框仍需单独核对。此规则不改变 Pose 关键点状态或 Hand ROI 裁剪。
- [第 2 轮原始候选重放](../data/Camera/comparison_exports/local_question_counterfactual_20261209T225326Z_0acd387568/report_zh.md)在相同 1 秒稳定窗口下使 B 从 0 到 1 条合格观测，C 从 0 到 6 条。B 和 C 均含第 500 帧 `cell phone` 候选，C 另有键盘和纸张候选。该重放没有实际语音或新增 API 请求，也没有第 500 帧的独立类别真值。第 3 轮需记录提问规则版本，跨轮差异可能同时受规则及训练影响。
- [纸箱别名和旧标注复算](../data/Camera/comparison_exports/cardboard_box_reassessment_e5e7e7db4ccd/README_zh.md)。统一 `box`、`cardboard box`、`纸箱`等写法。旧 DroidCam 核对中明确指纸箱的 8 个 `cardboard` 标签另存为修订参考，保留原值。同一批预测在涉及的帧上没有输出 `box`，因此纯本地 F1 仍为 47.37%，本地加 AI 仍为 48.74%。分别保留第 2 轮第 192 帧的 `box` 输出和第 404 帧的人工核对。

## 自动学习与问答的重新验收

- 冻结 A 的原始 YOLO26m。B 只允许实时用户反馈进入学习。C 用同样的反馈流程及真实视觉 API。轮间训练只用通过准入的自动来源，历史人工 val/test 只供评估。用于学习的像素也会从新的选择题评价中排除。
- 手附近或可靠手部 ROI 内的一帧低于 0.90 的候选可提问。新对话间隔至少 18 秒。多个物品时，优先使用已验证的左右手或相对位置，位置不足以区分时指向黄框。用户可以追问指的是哪一件物品。
- 实时窗口先显示并确认当前黄框，才准备语音。确认后暂存该处原始图像和框，旁边的实时画面继续更新。原 Track 丢失时，答案仍可记录到已展示的原物品，不投影到替代追踪目标。训练仍要求独立的同一目标多帧证据、合格的自动框和有效答复。单帧回答可能只产生类别记录。
- [先合成语音的排障实测](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_5aa3f4da3dd746ae/captures/run_a8a87bc947ff/capture_summary.json)完成 107 帧，15 次真实云端请求，估算 US$0.0047622。候选进入队列后在准备语音期间失去绑定，实际播报问句 0。此轮留存为排障记录，未并入[先锁定画面再准备语音的正式计划](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_af0e78c4b00747db/plan.json)。
- 选择题使用三轮已保存的原图和模型实际输出，逐框选择正确、错误、看不清或没有物品，再补录漏检类别。可为同一物品接受等价名称，原预测原样保留。候选正确率与整帧类别 Precision、Recall 和 F1 各用自己的分母。

## 同一本地 Whisper 后端的三轮重测

- Windows 语音排障的第 2 轮确认四次都检测到声音。三次没有转写，一次只有 0.021 的识别置信度。听取在播报结束后约 4–23 毫秒启动。动作计时结束后仍等待约 5.6 秒以收尾当前对话。 [Windows 排障记录](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_7535bfcd2b554b5b/captures/run_4c9ccf6b8f32/capture_summary.json)
- 用户选择本地 AI 并要求从第 1 轮重来。新计划冻结原始 YOLO26m，B、C 同用 Faster Whisper Base CPU int8，本地问答继续沿用已选英音。人工标签仅用于评价。原先确认的视觉授权和费用一并带入，历史估算已花 US$0.048344，另保留 US$0.02 未确定费用，新计划的视觉预算为 US$0.931656。语音无云端调用。 [新三轮计划](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/plan.json)
- 新第 1 轮录得 62 个同源模型帧，四组动作分别 13、16、16、17 帧。11 次真实视觉复核的本地用量估算为 US$0.0033433。Whisper 转写通过 3 次，处理时间分别为约 4.11、1.05、1.02 秒。B 的两次有效回答都纠正了提问时原物品的类别为 `camera`。C 的一次通过转写没有产生可以采纳的类别。 [第 1 轮录像及摘要](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/captures/run_4d6111c0bc59/capture_summary.json)
- 第 1 轮边界，B 的两条类名纠正都缺少足以入训的自动边框证据，跳过训练。C 用两条合格自动样本完成实际训练。旧开发集没有证明改进，候选保留供第 2 轮实验评估。 [按轮事件与训练证明](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/observations.jsonl)
- 第 2 轮的 29 帧实际用了 C 的第 1 轮实验候选 `cce0850f…`。本地转写通过 4 次，C 的两次类名纠正入库。C 完成 1 次真实视觉复核，估算 US$0.0002963，之后预算账本触发完整性保护。轮间没有新增合格训练样本，第 3 轮按开发模型选择规则加载初始权重，保留各分支的识别记忆。 [第 2 轮录像及摘要](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/captures/run_9d8a49be8262/capture_summary.json)
- 第 3 轮第一次启动后，监控端只读打开 Windows 日志碰到了文件共享冲突，采样在两帧后中断。改用允许读写共享的监控，并给 Windows 的追加文件打开加入短时重试。重录的第 3 轮完成 54 帧，四组动作均有推理记录，视觉 API 返回 18 次。B 自动采纳 1 条回复。第 3 轮两组均缺少新增合格样本，完成了准入检查。 [第 3 轮录像及摘要](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/captures/run_682831530b98/capture_summary.json)
- 三轮完整录像合计 145 个同源模型帧、12 张原图及其对照图。8 次自动对话中采纳了 5 条真人回复，B 3 条、C 2 条。三轮合计 30 次有效采集的真实视觉复核。计入中断轮的 1 次请求，账本估算 US$0.0092563，无新增未结算预留。没有云端语音调用。类别转写、类别纠正、训练和模型部署各有独立的成功条件。
- [选择题核对](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/human_reviews/review_a332c1762533/review_manifest.json)已从三轮完整录制生成。12 帧、101 个候选均通过来源筛选。用户可按真实物品判断框内类别，并补录整帧漏掉的类别。评级用于本工作场景的比较。本次训练历史和视频轨迹不足以推断跨环境准确率或逐轮提高。
- 最终联测通过 243 项，覆盖 Windows 日志打开重试、预算完整性、本地转写、收音边界、实时采样、答复绑定、样本准入和选择题评分。真实麦克风上的有效回复、三轮视频和视觉 API 结果另由上述实测文件留证。

| 轮次 | 原始录像 | 同屏对照 | 截图清单 |
| --- | --- | --- | --- |
| 1 | [原始](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/captures/run_4d6111c0bc59/media/capture_video/capture_20261210T000116Z_e97baaf920/media/camera_test_media_20261210T000116Z_5474292795/original.avi) | [同屏](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/captures/run_4d6111c0bc59/media/comparison/camera_test_media_20261210T000117Z_ae85a2dba0/preview.avi) | [4 张对照图与原图](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/captures/run_4d6111c0bc59/media/comparison/camera_test_media_20261210T000117Z_ae85a2dba0/manifest.json) |
| 2 | [原始](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/captures/run_9d8a49be8262/media/capture_video/capture_20261210T000401Z_f289746578/media/camera_test_media_20261210T000401Z_b941a74203/original.avi) | [同屏](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/captures/run_9d8a49be8262/media/comparison/camera_test_media_20261210T000403Z_44de336cde/preview.avi) | [4 张对照图与原图](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/captures/run_9d8a49be8262/media/comparison/camera_test_media_20261210T000403Z_44de336cde/manifest.json) |
| 3 | [原始](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/captures/run_682831530b98/media/capture_video/capture_20261210T000737Z_2b727ea373/media/camera_test_media_20261210T000737Z_bb665ecf52/original.avi) | [同屏](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/captures/run_682831530b98/media/comparison/camera_test_media_20261210T000738Z_5077b8918e/preview.avi) | [4 张对照图与原图](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/captures/run_682831530b98/media/comparison/camera_test_media_20261210T000738Z_5077b8918e/manifest.json) |

### 人工核对结果

参与者完成 101 个候选判断与 12 帧整帧确认。候选正确率按明确判断的框计算，同帧重复类别在整帧指标中只计一次。

| 方案 | 候选正确率 | 类别 Precision | 类别 Recall | 类别 F1 |
| --- | ---: | ---: | ---: | ---: |
| A 原始模型 | 57.41% | 76.47% | 46.43% | 57.78% |
| B 本地识别加语音反馈 | 59.26% | 76.47% | 46.43% | 57.78% |
| C 视觉云端复核加语音反馈 | 69.23% | 80.00% | 71.43% | 75.47% |

C 相对 A 的候选正确率增加 11.82 个百分点，类别召回增加 25.00 个百分点，F1 增加 17.69 个百分点。少漏 14 个帧内类别，多报 2 个。C 三轮的 F1 依次为 80.00%、66.67%、76.19%。第 2 轮仅完成一次实时视觉复核，且是唯一加载实验训练权重的一轮。此结果衡量本次系统的整体识别表现，无法单独估计微调带来的变化。审核在同一开发环境下完成，模型来源隐藏，预测类别对审核人可见。

[完整评分报告](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/human_reviews/review_a332c1762533/evaluations/quick_evaluation_24accab8988b/report_zh.md) · [逐帧与按轮结果](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/human_reviews/review_a332c1762533/evaluations/quick_evaluation_24accab8988b/summary.json)

### 同权重开发帧复算与新机位协议

单取第 1、3 轮使用相同 YOLO26m 初始权重的 8 帧，按两轮合计 TP／FP／FN 重新计算。A 与 B 均为 17／6／25，F1 为 52.31%。C 为 32／8／10，F1 为 78.05%。这批旧开发帧仍含各分支自己的实时状态、记忆和问答，只能说明同权重下的整体系统表现。

新机位实验用 iPhone 的 DroidCam 视频流。A、B、C 共用同一份 YOLO26m 权重、Pose 和 Hand ROI，均关闭训练、记忆和语音。只在 C 开启视觉云端复核。99 个预设类别和检测参数在采集前冻结。[实验计划](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_b3afa28cba7340f7/plan.json) · [采集配置](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_b3afa28cba7340f7/captures/run_d152d3302ada/run_configuration.json)

正式采集 60.86 秒，收到 1,827 个 640 × 480 录像帧，四组动作分别有 11、11、12、9 个同帧推理样本。A、B 在全部 43 个样本上的类别集合一致。C 发出 15 次视觉请求，估算费用 US$0.00532，API 延迟中位数 3.04 秒，最慢 3.73 秒。38 个推理样本的 C 输出含云端候选或该候选的有效复用，其中的检测通过人工核对计分。四张按动作分段抽取的评分原图，与前一项开发实验的源帧哈希均不同。[采集摘要](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_b3afa28cba7340f7/captures/run_d152d3302ada/capture_summary.json) · [人工核对清单](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_b3afa28cba7340f7/human_reviews/review_fc68d90aa289/review_manifest.json)

[手机原始录像](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_b3afa28cba7340f7/captures/run_d152d3302ada/media/capture_video/capture_20261210T004554Z_f12d91580b/media/camera_test_media_20261210T004554Z_b754b8b7f1/original.avi) · [A/B/C 对照录像](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_b3afa28cba7340f7/captures/run_d152d3302ada/media/comparison/camera_test_media_20261210T004556Z_ccc04e1bb8/preview.avi) · [截图清单](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_b3afa28cba7340f7/captures/run_d152d3302ada/media/comparison/camera_test_media_20261210T004556Z_ccc04e1bb8/manifest.json)

参与者核对了 64 个候选并确认全部 4 帧。随后确认这批画面没有杯子，两帧中的 3 个杯子框从正确改为误报，实际物品类别留空。复算沿用其余人工答案和原始模型预测。每帧同一类别只计一次，允许认可等价名称。审核人能看到候选类别，模型来源被隐藏。

| 方案 | 候选框正确率 | 类别 Precision | 类别 Recall | 类别 F1 | TP／FP／FN |
| --- | ---: | ---: | ---: | ---: | ---: |
| A／B 本地识别 | 55.77% | 74.07% | 80.00% | 76.92% | 20／7／5 |
| C 本地识别加视觉云端复核 | 60.71% | 75.00% | 84.00% | 79.25% | 21／7／4 |

C 的同帧类别 F1 提高 2.32 个百分点，少漏 1 个帧内类别，误报类别数相同。差距来自第 1563 帧 C 认出了本地漏掉的罐子。三组都将杯子误报到四张核对帧，也都漏掉了四帧中的相机。手机实测收到的 15 个云端结构化返回没有给出相机类别。[修正后评分](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_b3afa28cba7340f7/human_reviews/review_fc68d90aa289/evaluations/quick_evaluation_89993f3b68de/report_zh.md) · [第 1563 帧对照图](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_b3afa28cba7340f7/captures/run_d152d3302ada/media/comparison/camera_test_media_20261210T004556Z_ccc04e1bb8/capture_000002_frame_1563_comparison.png) · [修正前评分](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_b3afa28cba7340f7/human_reviews/review_fc68d90aa289/evaluations/quick_evaluation_667a5a57c142/report_zh.md) · [修正前人工答案](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_b3afa28cba7340f7/human_reviews/review_fc68d90aa289/answers_before_cup_correction_5b0c1bbc57ea.json)

这组结果衡量一个手机机位的四张审核帧。旧工作台上的 C 整体增益与本轮的纯视觉对照属于不同运行配置。跨环境表现和持续训练的增益仍需各自的独立评估。
