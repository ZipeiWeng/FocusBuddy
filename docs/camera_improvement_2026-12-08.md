# Camera recognition improvement — 2026-12-08

这是持续改进记录，**不是 80% 验收通过报告**。目标是比较冻结的原型 `YOLO26m + Hand ROI` 与增强方案；增强方案可以增加经过验证的识别记忆、独立本地识别模型及已获授权的 AI 证据。不能把不同来源的输出改称为云端 AI，也不能把“入库”改称为“已经训练 YOLO”。

## 本轮边界

- 仅使用此前明确保存的摄像头资料做离线分析，没有开启摄像头、重新录制、调用新的云端 API 或训练模型权重。
- 既有人工框、原始预测、视频和历史报告均保留；派生结果写入新的目录。
- 原型权重 SHA-256：`401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7`。原型不读取增强方案的参考样本、记忆或 AI 结果。
- 新模型试验没有改变正式 Camera 默认配置。

## 为什么此前加了 AI 没有测得提升

此前对照分支使用相同的 YOLO 权重。人工标注主要进入评价/识别记忆，**没有执行权重训练**，也没有一条完整的运行时通路让所有用户纠正立即改变当前输出。

在 2026-12-08 的历史录制中，AI 已能返回整图中的额外物品，但该录制没有启用场景发现输出。四次实际请求的等待时间为约 26.6–42.6 秒；物体身份、位置或可追踪画面发生变化后，旧答案不能安全地直接贴到当前物体上。历史输出中被采用的缓存主要重复确认了水瓶，未改变这八张标注帧的类别结果。

本轮修复了两个独立的运行时问题：失效请求留下的去重预约可能阻止新证据请求；裁剪请求返回时也必须先关联当前画面，再校验原物体的可见性/外观。修复不放宽身份和过期检查；不能据此说历史录制已经变得更准确。

## 数据与评价规则

现有人工框来自 16 张不同原图、两个采集会话，没有经过确认的新物理环境 ID。所有这些图已经在开发中被查看/使用，登记为 development，不能重新命名为独立最终测试。

资料审计后，普通 YOLO 训练导出目前只有四张无遮挡/未知区域冲突且框标注完整的图、58 个框。其他图仍保留，但普通 YOLO 导出不能把未标完整、遮挡或未知区域直接当成背景。相机/扬声器训练实例不足，也没有独立测试集；因此本轮没有为了“看起来训练了”而用这些资料更新权重。原因是数据条件不足，不是重新索取已经给过的训练许可。

本轮开发评分使用最新八帧的用户标注：110 个可见物体、七个遮挡区域。统一类别映射、逐帧空间去重和 IoU ≥ 0.50 的类别正确匹配。遮挡区域不冒充可见正例；没有人工标注的其他帧不算正确或错误。

继续工作时采用的保守定义是同时要求 Precision 和 Recall ≥ 80%，在至少两个真正留出的新环境分别评价，每环境至少 50 个可见标注物体。这是明确告知的工作假设，不声称用户已亲自确认，也不需要等待额外批准才能做本地开发。它只能证明预先声明的物品范围和已测环境，不能保证所有未来新物体。早先保存的“待确认规则”报告保持原样；新的规则另存版本。

`recognition_improvement_protocol.py` 检查规则指纹、数据角色、会话/像素/环境重用、标注完整性及每环境指标。当前结果应为 `NOT_MET`，不能仅取一个较高百分数报达标。

## 已测的本地参考识别试验

使用旧会话的人工确认可见框给冻结的 YOLOE-26s 提供视觉参考；每类固定选择面积最大的有效框，不用最新八帧的标签挑参考或调阈值。这是 **USER_REFERENCE visual prompting**，没有更新 YOLO 权重，不是新的付费 AI 请求。

同一批八帧、同一实体去重规则下的开发结果：

| 方案 | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结原型的真实录制输出 | 20 | 12 | 90 | 62.50% | 18.18% |
| 独立本地视觉参考模型 | 24 | 9 | 86 | 72.73% | 21.82% |
| 原型与参考模型的置信度合并试验 | 30 | 20 | 80 | 60.00% | 27.27% |

视觉参考方案在这批开发帧中有所改善，但仍大量漏检。简单合并增加误检，不能作为已验证的部署方案。不同模型的置信度尚未校准。这些数字不是整个视频的准确率，也不是跨环境验证结果。

旧参考只有 12 个类别，最新可见物品中有 40/110 个不在参考类别中；单靠这种参考方式无法达到整体 Recall 80%。正在单独评估固定词表的本地开放词汇识别，不通过缩小考题范围制造高分。

实测 CPU 时间：八帧参考推理总试验约 7.30 秒，模型加载约 2.55 秒；首次预测约 2.33 秒（含预热），后续单帧约 0.125–0.172 秒。不能把这组离线耗时当作完整实时 Camera 系统的 FPS。

固定词表的本地 YOLOE-26s 开放词汇试验也单独保存。先声明项目全部实体词，再声明显示器等类别的物理别名，最后增加用户此前明确要求的扬声器/电子元件；不根据新八帧标签挑选词或更改 0.25 候选阈值。三个方案都没有测得足够提升，未用于正式配置：

| 独立本地文本词表方案 | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部既定 20 个实体类 | 21 | 23 | 89 | 47.73% | 19.09% |
| 24 个物理别名 prompt | 23 | 20 | 87 | 53.49% | 20.91% |
| 27 个含此前用户需求的 prompt | 23 | 22 | 87 | 51.11% | 20.91% |
| 同一 27 词，s + 全图及四角局部输入 | 24 | 32 | 86 | 42.86% | 21.82% |
| 同一 27 词，m + 全图输入 | 23 | 20 | 87 | 53.49% | 20.91% |

这三次 CPU 开发试验各约 7 秒，含加载与文本特征准备。固定词表文本特征也是本地模型条件输入，不是人工确认标签或云端 API。模型依赖仅安装在独立的临时虚拟环境，基础 Python 没有安装 CLIP；原型 YOLO26m 哈希再次核对不变。

局部输入方案每帧使用全图与四角五个视图，局部尺寸由当前图像的 2/3 宽高动态计算，保留原始局部框及映射后的源图坐标，不依赖固定桌面位置；触及局部边缘的截断框不进入候选。它每帧约 0.70–0.92 秒，八帧试验共约 11.55 秒；m 全图约 0.31–0.49 秒/帧，共约 8.19 秒。两者仍未改善到可部署的水平，额外算力不等于可靠性提升。复现环境、命令和模型来源见 [本地开放词汇实验](local_open_vocabulary_experiments.md)。

## 人工确认现在如何影响当前输出

增加了一条增强分支反馈通路：语音确认成功的 `USER_CONFIRMED` / `HUMAN_VERIFIED` 记录，在来源、当前连续目标及唯一检测框仍一致时，投影到增强分支的当前类别中。结果明确记为 `source=user`，保留记录 ID 和修订版本，置信度/不确定度为 null，不写成 AI 模型的答案。

数据库读取和复核在后台执行；等待或失败时不采用标签。丢失身份、换目标、换 session、删除/修订记录、reset/close 等情况有独立检查。外部进程修改由下一次异步数据库快照发现，不能承诺瞬时撤销。

它没有训练 YOLO，也不把旧答案凭相似外观套到新物体，更没有据此证明 API 调用减少。真实运行尚未重新验证。启用方式及边界见 [人工确认反馈说明](verified_recognition_feedback.md)。

## 历史录像重放的结果与限制

离线重放保留 260 条观测，以历史观测中第一次出现响应的时间调度四个 AI 结果，没有提前答案或回填旧帧。20 帧有精确原 PNG，235 帧只能使用明确标记的 MJPG 解码代理，五帧缺少可核验画面时重置连续性。

严格身份校验下没有新增可采用的当前发现，八帧评分仍为 62.50% / 18.18%。这说明当前保存资料不足以证明“打开发现功能就一定改善实时结果”；代理压缩、漏存画面及 API 等待造成的追踪失效都是限制。

进一步定位到一个真实边界问题：七个 `object_left_frame` 都发生在原本贴边的框，经光流/仿射变换后只越界约 0.010–0.062 像素，并不证明真实物体已离场。现仅对传播框小于 0.25 像素的数值越界裁回可见画面，保留裁回前的框和溢出量；源 AI 框仍严格检查，明显越界、身份变化及外观检查不放宽。

修复后的另一次重放有 41 帧采用了 AI 的 wall calendar 结果，但最新八个开发帧仍为 TP 20、FP 14、FN 90，即 Precision 58.82%、Recall 18.18%。它揭露了额外结果中的框位置/物体粒度问题，**不是准确率提升**。四张 API 原始源图没有同源的独立人工框，不能给它们编造源图准确率。修前与修后报告均保留。

## 文件与复现

代码：

- `data_collection/Camera/verification_engine.py`：请求去重和返回结果的当前身份校验。
- `data_collection/Camera/ai_scene_discovery.py`：场景发现的保守重新关联。
- `data_collection/Camera/camera_visual_prompt_experiment.py`：隔离的视觉参考试验。
- `data_collection/Camera/camera_text_prompt_experiment.py`：隔离的固定词表本地试验。
- `data_collection/Camera/verified_feedback_bridge.py`、`verification_runtime.py`：增强分支的当前连续目标人工确认反馈。
- `verification_comparison.py`：保留人工来源及记录版本，避免归因给先前 AI 模型。
- `scripts/start_camera_live.py`、`scripts/start_camera_learning_comparison.py`：传递显式 `--enhanced-memory-dir`，默认隔离行为保持不变。
- `data_collection/Camera/verification_recorded_replay.py`：保留真实到达时机的离线重放。
- `data_collection/Camera/recognition_training_readiness.py`：训练资料审计，不启动训练。
- `data_collection/Camera/recognition_improvement_protocol.py`：独立最终验收检查。
- `scripts/prepare_camera_improvement.py`、`scripts/assess_camera_improvement.py`：登记已暴露开发资料、冻结规则、输出验收报告。

本地私有结果位于 `data/Camera/cameraActivityDataCollection/verification/improvement_runs/`：

- `improvement_20261208T224947Z_160aefdd/`：早期待确认草案，保留原样。
- `improvement_20261208T230649Z_b396b97b/`：采用明确工作假设的新规则、16 帧 development 登记及 NOT_MET 报告；最终保留测试帧为零。
- `visual_reference_20261208T224958Z_ee6deadd/`：原始预测、参考特征、统一去重的两个对比清单及评价结果。
- `recorded_replay_20261208T225338Z_3a2dc1af/`：260 行重放 CSV、输入哈希审计和报告。
- `discovery_diagnostic_20261208T225631Z_77aa3841/`：出界、坐标约定和源图对应的诊断。
- `recorded_replay_20261208T225843Z_5b394061/`：数值边界修复后的独立重放结果。
- `taxonomy_text_canonical_20261208T230050Z_b8bcea8d/`、`taxonomy_text_physical_aliases_20261208T230124Z_5574f129/`、`taxonomy_text_prior_request_extension_20261208T230145Z_65046448/`：三个预声明词表的本地试验。
- `taxonomy_text_prior_request_extension_tiles_20261208T230444Z_b65b9cd6/`、`taxonomy_text_prior_request_extension_20261208T230556Z_9ec3665b/`：固定局部输入和中型模型的独立试验。

离线同图预览：`data/Camera/comparison_exports/improvement_review_20261208T230254Z_654097d2/index.md`。八张图分别展示冻结原型、本地视觉参考候选和用户参考框；它不是新录制的实时视频，颜色不代表预测正确。

纯本地测试（不连接摄像头或 API）：

```powershell
py -3.12 -X utf8 -u -B -m unittest tests.test_prepare_camera_improvement tests.test_recognition_improvement_protocol tests.test_recognition_training_readiness tests.test_camera_visual_prompt_experiment tests.test_verification_recorded_replay tests.test_prepare_live_pipeline_review tests.test_live_pipeline_evaluation -q
```

本轮最终联合回归实际通过 **478 项、0 失败、0 错误、0 跳过**，记录在 `regression_20261208T230837Z_38f49893/test_result.json`。复现：

```powershell
py -3.12 -X utf8 -u -B tmp/run_camera_improvement_regression_20261208.py
```

该脚本显式加入旧 Camera 测试需要的兄弟测试模块路径。首次直接按包名启动时有一项旧测试因该导入约定失败；修正启动方式后完整通过，没有为通过测试改动其断言或产品逻辑。这些是合成数据/临时数据库回归，不是新的摄像头、语音或真实 AI 验证。两个启动脚本的 `--prepare-only` 参数检查也实际通过，均报告 camera_opened=false、api_calls=0。

离线重放：

```powershell
py -3.12 -X utf8 -u -B -m data_collection.Camera.verification_recorded_replay --run-dir "data/Camera/cameraActivityDataCollection/verification/learning/recordings/learning_comparison_20261208T143731Z_8a4773827c" --ground-truth "data/Camera/comparison_exports/live_review_20261208T144602Z_69570d48/confirmed_reviews/chat_20261208T222806Z_9c23e19e/independent_ground_truth.json"
```

目前没有执行 YOLO 微调、正式模型切换、云端复核或新的跨环境实测。后续真实验收仍需要新环境、独立完整人工标注及冻结后的测试；不能在已有八帧上反复调参后宣称泛化成功。

## 后续补强：候选冻结和新环境资料登记

继续按当前文件 SHA/mtime 核对后，没有新的独立人工标注。现有登记仍是 16 张已暴露开发图、两个会话、未知物理环境；最终留出测试为零。

补上了此前验收工具的实际缺口：不仅冻结协议，也绑定最终候选的代码、模型、实际配置和预声明采样计划。新增 [新环境最终测试入口](camera_final_test.md) 复用现有人工标注导出，不需要重建标注界面或手工拼接两个环境的参考文件。

本次改动：

- 新增 `scripts/register_camera_final_test.py`：只读核验显式工件、生成候选摘要、登记新环境完整标注并累计参考数据。没有创建实际候选冻结或真实最终测试登记。
- `recognition_improvement_protocol.py`：检查评价输出与候选摘要一致、采样晚于候选冻结、预声明环境/帧数完整，以及 registry 的人工完整性不能被评分摘要升级。
- `scripts/assess_camera_improvement.py`：再次检查实际代码/权重/配置文件，变化或缺失时不得通过。
- `evaluate_live_pipeline.py`：保留候选身份；不同候选的 CSV 不得混用，部分帧缺少身份时不能成为最终测试。
- `scripts/prepare_live_pipeline_review.py`：人工明确确认的空画面也导出，供统计额外误检；尚未确认的默认空帧仍不能当作完整标注。

SQLite 记忆特别处理：主数据库 SHA 不变并不代表 WAL 内标签未变，因此活动 SQLite 侧文件使冻结/复核失败，需要先准备一致、停止写入的独立输入。没有复制、修改或关闭真实使用中的数据库。

上述范围实际 **60 项联合测试通过**（包含新入口 13 项），使用假模型、合成 PNG、临时 SQLite 和模拟人工审计；没有设备、模型推理或真实 API 请求。它与上一阶段 478 项回归有重叠，不能相加成独立测试数。

```powershell
py -3.12 -X utf8 -u -B -m unittest tests.test_register_camera_final_test tests.test_assess_camera_improvement tests.test_recognition_improvement_protocol tests.test_prepare_live_pipeline_review tests.test_live_pipeline_evaluation tests.test_prepare_camera_improvement -q
```

新验收报告另存于 `improvement_20261208T230649Z_b396b97b/acceptance_586b9b8b3cec/acceptance.json`，仍为 `NOT_MET`。该阶段报告时正式采集器尚未接入自动冻结标记；后续接入情况如下，实际新环境采样仍未进行。

## 自动记录候选身份的接入结果

新增 `data_collection/Camera/candidate_runtime_binding.py` 和 `scripts/camera_candidate_options.py`，两个启动器可从真实归一化参数导出配置并立即退出。`live_yolo.run`、受控入口及 `VerificationRuntime` 在相应加载/写入前核对签名；每帧实际预测与验证 CSV 自动带候选摘要、冻结时间及预声明环境，评分时再与 registry 逐帧比较。

本地模型按文件内容、长度及加载方式绑定；同内容合法 `.pt` 副本可等价，未处理的 YAML/外部 backend 不被冒充为冻结权重。成功核对后加载该绝对路径。没有提供签名时不导入新绑定模块或读取候选工件。原有预算账本不重置，既有 Camera 与 Benchmark 默认行为保留。

该签名路径当前拒绝未支持的既有 engine memory、在线语音反馈或外部自定义 provider/engine 注入；正式受控实现有单独检查。普通非签名的记忆/语音功能继续保留。这一边界没有被当作“完整个性化增强方案已验收”。Ephemeral 原有的不持久保存行为也保持。

本轮最终联合回归实际 **525 项通过，0 失败、0 错误、0 跳过**，记录：`regression_20261208T233921Z_230b714b/test_result.json`。包括假权重的实际参数导出 → 冻结 → 签名准备命令的小型端到端测试，以及真实 AdaptiveEngine/Mock 处理链的逐帧标记测试；没有加载假视觉模型作推理，没有相机、麦克风或真实云端调用。

```powershell
py -3.12 -X utf8 -u -B tmp/run_camera_improvement_regression_20261208.py
```

运行命令及支持边界见 [最终测试入口](camera_final_test.md)。在 2026-12-08 23:40 UTC 再次核对，仍只有已知的四份人工 review 文件（其中有同图旧副本及未完成标注），没有新的独立标注。当前登记仍是 16 张 development、0 张 final_test、未知物理环境；原型 SHA 仍为本文开头记录的值。

因此，**独立跨环境 80%/80% 尚未达到**。后续必须取得真实新环境样本和独立人工标注，并补充旧场景的真实来源信息；已有开发帧、Mock 输出、AI 参考或增加单元测试数量均不能替代。已向用户发出醒后配合采样的问题。没有为等待用户而开启摄像头或继续对旧八帧调阈值。
