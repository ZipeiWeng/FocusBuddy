# Phase 3：右侧肘腕缺失与人物裁剪审计

本审计读取 2026-12-07 的 25 帧实验清单与本地 Full/Heavy 配对 JSON：
`data/Camera/cameraActivityDataCollection/pose_accuracy/ai_reference/758ddf6353c944adb29758c696d45204/`。
未重新调用云端 AI，未改写标注、历史 CSV 或旧 Benchmark。本轮只核对模型分数、原始坐标标记与过滤原因；这些不是人工 Ground Truth，也不能证明真实遮挡或人体左右身份。

## 右侧长期被拒绝的直接原因

25 帧中 21 帧有可比的 Pose 输出；另 4 帧因多个人物候选共同 `NOT_RUN`，不计入以下分母。左右编号始终沿用人体自身定义：右肘 14、右腕 16，未按屏幕左右交换。

| 21 个可比帧 | Full 右肘 | Full 右腕 | Heavy 右肘 | Heavy 右腕 |
| --- | ---: | ---: | ---: | ---: |
| 模型 visibility < 0.5 | 21 | 15 | 21 | 20 |
| 模型 presence < 0.5 | 13 | 8 | 0 | 0 |
| 上游 `score_qualified` | 0 | 6 | 0 | 1 |
| 最终通过 Reliability | 0 | 0 | 0 | 0 |

**Heavy 右肘主要是模型可见性问题，而非少量几何异常被过严过滤。** 其 visibility 均值 0.0163、中位数 0.0146、最大 0.0340；21 帧的 presence 均不低于 0.672。高 presence 不代表关节可见或位置正确，不能只看 presence 就放行。

Heavy 右腕 visibility 均值 0.2317、中位数 0.1876，20/21 帧低于阈值；presence 均不低于 0.850。全部 21 帧还受 `same_side_arm_support_unreliable` 约束，因为右肘从未可靠。

唯一分数合格的 Heavy 右腕出现在 **frame 153**：visibility 0.7878、presence 0.9990。其坐标未被修改，但上游 `PoseObserver` 已因同侧手肘缺失添加 `arm_chain_incomplete`，随后 Reliability 添加 `same_side_arm_support_unreliable`。这是值得复核的链支撑门控案例；没有可靠真值时，不能判定该拒绝一定正确或过严。Phase 3 沿用现有可靠性要求，不将这一点直接放行生成 Hand ROI。

右腕另有 1 帧 `outside_frame` / `crop_boundary_suspected`，右肘 Heavy 没有这种原因。右侧没有记录到 `possible_left_right_identity_swap`、`left_right_overlap_ambiguous`、时序位置突跳或骨长变化作为直接拒绝原因。

## 遮挡、左右身份与规则严格程度的区别

- **遮挡证据**：低 visibility 是模型给出的遮挡/不可见指示，不能独立证明手臂实际被遮挡。现有侧面、低分辨率画面可能使远侧手臂难以观测，也可能存在模型定位失败。
- **左右身份**：没有触发身份异常，不能证明左右身份正确。身份检查需要前后帧具备分数合格的左右候选，而本组右肘始终没有这种候选；持续性左右误认可能不会被检测到。AI 参考自身也有左右不确定，不能用其“纠正”模型。
- **过滤严格程度**：对于仅 wrist 分数合格、elbow 不可靠的情况，现有完整手臂支撑规则可能拒绝一个实际上可见的手腕；frame 153 是明确的复核对象。直接全面降低 visibility/presence 阈值，会同时放行 visibility 最大只有约 0.034 的右肘，缺乏依据，因此本次不这么做。

后续短实测应让用户按人体自身的左右手分别单独抬手，在预览中核对编号，记录当前分数与原因。需要独立核实可见手腕的定位，才能决定是否建立更有针对性的腕点准入规则；不能以通过数量增加作为正确性依据。

## 人物裁剪是否遗漏伸出的手

原实验实际使用人物裁剪的有 **20 帧，20 帧请求的留白均被源图边界截断**。另外 1 个可比帧（frame 864）因扩大后的框覆盖整张图而已经使用全画面；其 Heavy 右肘 visibility 仍为 0.0240、右腕为 0.4671。因此裁剪值得修复，但不是全部右侧失败的充分解释。

其余 4 帧是多个人物候选，原受控对照实验没有运行 Pose。这是原实验的设计，历史文件保持原样。新的正常采集可以保留全画面 Pose 原始结果，同时仍将人物身份不明的关键点标为未知，不用于 Hand ROI。

`pose_input.py` 新增独立的 Phase 3 安全入口，保留旧 `prepare_pose_input()` 的默认行为，使历史 Benchmark 不被悄然改变：

```python
pixels, transform = prepare_safe_pose_input(frame, current_yolo,
    mode="person_crop", padding=0.35, min_person_confidence=0.5)
mapped = map_pose_to_frame(raw_pose, transform)
retry_reason = pose_needs_full_frame_retry(mapped, transform)
```

- `prepare_safe_pose_input()` 继续使用当前帧人物框和按人物尺寸计算的边缘留白；请求留白被裁去，或人物框触及源图边界时，使用整张原图进行 Pose。候选裁剪、截断侧、原原因和实际输入区域都保留在元数据中。
- 原裁剪缺人、多人物、低置信、异常框或扩大后已覆盖全图时，保留原先明确的全画面回退原因。
- 如果合法裁剪后的当前 Pose 缺失/失败、任一手腕缺失或不满足已有分数要求、有效上肢点接近/越过 ROI 边缘，可请求一次**同帧全画面 Pose**。这说明裁剪结果不够可靠，不宣称已经证明手被裁掉。
- 全画面结果不会再次触发重试。调用者保留第一次裁剪模型原始输出、第二次输出和分别耗时，不能覆盖初次结果。
- `map_pose_to_frame()` 原始 `model_x/y/z` 与源图归一化坐标关系不变；没有镜像、二次缩放、固定桌面坐标、坐标填零或左右交换。

对于这批旧数据，新安全策略会放弃 20 个有截断的实际裁剪，另 5 个保持全画面输入；这只是读取元数据后对策略的预测，**没有重跑旧实验，也不是新的定位准确率结果**。

全画面回退只能保留摄像头已经拍到的像素，不能恢复画面之外的手，不能恢复 320×240 中不存在的细节，也不能消除身体/桌面遮挡。若原始画面本身没有双手，调整机位或视野仍可能是必要条件。

## 合成测试

新增 `tests/test_phase3_pose_crop.py`，验证留白截断/源边界回退、动态框移动、原坐标映射、旧函数行为、缺腕和边缘重试、错误状态、左右候选歧义及全画面不重复推理。测试不连接摄像头，不保存图像，不调用 API，不证明真实腕肘定位更准确。
