# 已确认类别如何反馈到实时识别

目前语音确认会同时完成两件事：保留 `USER_CONFIRMED` / `HUMAN_VERIFIED` 的本地版本记录，并将该类别反馈给增强分支中仍连续可追踪的同一个物体。左侧本地 YOLO / Hand ROI、原始检测框、模型权重及历史 CSV 均不改变。

生效链路：

1. 用户回答已经显示的原始画面中的指定物体，现有控制器检查来源、问题、记录版本及当前交互。
2. 确认成功后，异步读取已确认记录和对应修正审计；不会把 AI 伪标签直接当作用户答案。
3. 后台再次以只读、无锁等待方式检查记录是否被删除、失效或修改。摄像头主循环不读取数据库，只消费已经完成的校验结果；待校验或读取异常时不采用该标签。
4. 原始 request / session / frame / sample / 像素摘要 / 框必须与确认对象一致；当前 `question_geometry` 的 ID、generation 和当前帧校验必须仍然有效。
5. 必须对应唯一的当前检测器物体及原始检测框。缺失、遮挡导致跟踪失效、换物体、换场景或身份不明确时不套用旧答案。
6. 在生成 `current_predictions` 前，只改变增强分支公开的物体身份。证据显示 `source=user`、`identity_authority=user_or_human`；置信度和不确定度为 `null`，不会捏造 100% 置信度。原来与本地类别的冲突仍明确保留。

不覆盖无法排序或更新的人工判断，也不覆盖来源帧晚于提问依据的新 AI 证据。每份后台校验快照只消费一次，随后重新安排校验；完成时间超过 3 秒的快照、重置前的 epoch 或关闭后返回的结果不能采用。这个 3 秒限制针对校验结果的新鲜度，不会删除已确认的数据库标签。

外部进程删除、失效或修订记录，需要下一次后台校验才能发现；发现后移除旧的内存记录。异步快照读取完成与使用之间仍有时间间隔，不能保证跨进程瞬时撤销。最新的连续目标身份、来源和几何验证仍必须在采用时通过。

## 启用和存储

该反馈链路需要现有的 `--local-voice-feedback`、`--ai-scene-discovery` 及非 `ephemeral` 的候选记忆。没有启用语音反馈时，不会启动此桥接器；`ephemeral` 不保存识别记忆。

若希望多次实验的**增强分支**使用同一个本地数据库，明确指定路径：

```powershell
py -3.12 scripts/start_camera_live.py --ai-verification mock --local-voice-feedback --enhanced-memory-dir "data/Camera/cameraActivityDataCollection/verification/enhanced_memory" --prepare-only
```

这条命令只检查配置，不打开摄像头、麦克风或 API。删除 `--prepare-only` 才启动本地 Mock 流程；Mock 只验证链路，不表示真实 AI 识别质量。真实云端模式仍需要原有的图像上传授权及预算，本文没有启动新的云端请求。

受控对比入口也支持同一个显式参数：

```powershell
py -3.12 scripts/start_camera_learning_comparison.py --allow-cloud-vision --local-voice-feedback --enhanced-memory-dir "data/Camera/cameraActivityDataCollection/verification/enhanced_memory" --prepare-only
```

这一条仍只检查配置；去掉 `--prepare-only` 会开始原有的付费对照实验，请先确认相应授权。没有指定路径时，维持原来的各次实验目录，不自动跨实验共享。底层入口同时接受原名 `--ai-discovery-memory-dir`。

数据库位于指定目录的 `users/<verification_user>/recognition_memory.sqlite3`。它与冻结的本地基线数据库分开，不跨用户共享。日志保留修正记录 ID、revision、原始来源、连续目标身份和跟踪验证依据；不会因类别确认额外保存照片。

## 当前限制

- 该桥接器不改变引擎 API 调用决策，不能据此声称请求数量减少。
- 持久化记录不代表可以把旧类别自动套给新 track 或新 session；相似外观也不是同一物体的证明。
- 用户只确认类别，不等于确认 Bounding Box、完整帧标注或真实 Ground Truth，也不授权保存训练图片。
- 这条反馈通路本身不训练或替换 YOLO。用户已要求改进模型；本轮未启动权重训练的实际原因是资料审计后只有四张适合普通 YOLO 导出的完整清晰标注帧，且没有足够独立测试资料。后续应在已授权的图像范围内准备经过核查的框和类别、合理的数据划分及独立测试；新增私人图像不得因这条类别确认被自动纳入训练。
- 已有开发样本的改善不能证明跨环境准确率达标；目前没有新的独立保留环境验收结果。

## 测试

```powershell
py -3.12 -X utf8 -B -m unittest tests.test_verified_feedback_bridge tests.test_ai_discovery_runtime tests.test_ai_discovery_memory tests.test_ai_discovery_attachment tests.test_ai_discovery_predictions tests.test_verification_profiles tests.test_camera_learning_baseline_launcher -q
```

这些测试使用模拟检测、临时 SQLite 和假异步任务，覆盖当前源关联、基线不变、删除／版本失效、跨身份拒绝及启动参数传递，不是新的真实摄像头或麦克风实测。
