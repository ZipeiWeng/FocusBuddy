# FocusBuddy 课程证据目录

课程说明第 1–3 页要求能够复现设计和分析过程。最高档同时看技术与时间序列分析（40%）、硬软整合（10%）、方案深度（20%）和报告与复现（30%）。报告须给出可访问的代码、数据和不超过 5 分钟的演示链接。

## 写报告和剪演示先用这些

| 要证明的内容 | 主证据 | 可以支撑的结论 |
| --- | --- | --- |
| C 是否值得作为下一版的基础 | [三轮人工核对报告，审核时隐藏方案来源](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/human_reviews/review_a332c1762533/evaluations/quick_evaluation_24accab8988b/report_zh.md) · [逐帧评分与分母](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/human_reviews/review_a332c1762533/evaluations/quick_evaluation_24accab8988b/summary.json) · [实际录像、截图和按轮说明](focusbuddy_results_index_2026-12-09.md#同一本地-whisper-后端的三轮重测) | 12 帧、101 个候选核对中，A 和 C 的整帧 F1 为 57.78% 和 75.47%。三轮起落及不同模型权重仍需在报告中逐轮交代。 |
| 真人问答与自动学习为何分开计数 | [三轮事件与训练来源记录](../data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/observations.jsonl) · [筛选和收音规则](camera_closed_loop_learning.md) | 8 次自动对话采纳 5 条真人回答。类名入库、训练样本准入和采用新权重各有证据。 |
| 硬件数据如何进入共同时间轴 | [Camera＋PC idle 对齐](../data/Camera/comparison_exports/sensing_alignment_20261209T171900Z_8ac09102aaaa/report_zh.md) · [主 CSV 覆盖审计](../data/Camera/comparison_exports/coverage_audit_20261209T165203Z_cff8b1e927d1/report_zh.md) | 17 个摄像头观测、13 个 PC idle 样本、8/9 个共有时箱，支持短时工程集成。仍需单独报告真实连续覆盖与融合范围。 |
| 为何调整复核与实时流程 | [真实视觉超时](../data/Camera/comparison_exports/sol61_max_trial_20261209T144748Z_464445a9/report_zh.md) · [听到问题却未采纳的问答证据](../data/Camera/comparison_exports/voice_evidence_a687a081f099/README_zh.md) · [白相机误判](../data/Camera/comparison_exports/voice_evidence_1ba277a771a5/README_zh.md) · [纸箱别名与复算](../data/Camera/comparison_exports/cardboard_box_reassessment_e5e7e7db4ccd/README_zh.md) | 云端截止、问答绑定、物品混淆和评价口径各有真实例子，适合在报告中连接到后续设计选择。 |
| 代码和数据怎么复现 | [本地源码快照验证](../data/Camera/comparison_exports/reproduction_bundle_352275598587/local_verification.json) · [正式实验运行手册](camera_ai_value_runbook.md) · [交付检查](focusbuddy_completion_tracker.md) | 有经过解压验证的历史快照和运行方法。最终链接应更新到提交版，并检查阅卷者能打开。 |

交付演示从上面的关键测试各选一段，展示系统如何运行、主要结果、一次真实失败及修正。评分数据、原始同帧预测、独立人审、样本来源、配置和账本用于复现。完整工作录像和未脱敏传感器记录供本地追溯，在获得相应共享许可后再挑选提交材料。主数据覆盖和短时对齐证据分别保留。

## 整理范围

最近三轮的 6 个视频、12 组截图、逐帧数据、评分与训练记录作为主证据保留。早期录像如能解释一次选型、误判、失败或修复，则保留其原件与记录。报告中引用的旧试验仍可用于比较和反思。

旧导出中的重复录像按 SHA-256 等值合并，历史清单仍记录当时的导出文件名。当前可播放位置与重新组装方式见[旧录像位置清单](../data/Camera/comparison_exports/recordings_index.md)。进行中的程序依赖、已选语音模型和不同哈希的候选权重按原位置保管。

本次共移除重复副本 174 份，合计 2,086,363,657 字节。其中包括 29 份录像、144 张自动生成的重复评审缩略图，以及 1 份与登记权重完全一致的副本。每项均有保留路径与匹配的 SHA-256。需要单独打包旧导出时，可按记录把对应原件复制回旧文件名。 [逐文件整理凭据](../data/Camera/cleanup_manifests/duplicate_cleanup_receipt_2026-12-10.json)
