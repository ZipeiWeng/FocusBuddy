# FocusBuddy C 四源融合与任务相关性

C 是已选的视觉原型。YOLO26m、Pose Heavy、Dynamic Hand ROI 提供本地证据，可选视觉复核和语音确认继续由现有 Camera 入口管理。本地结果即时采用，后续复核只能通过 C 原有的同帧、同物体采用规则生效。

原工作台三轮类别 F1 为 C 75.47%、A／B 57.78%。手机独立机位同权重的四张图经修正后为 C 79.25%、A／B 76.92%。相机均漏检。这些数值评价物体类别，分心判断需要另外使用按时间标注的活动和工作目标。 [实验结果索引](../docs/focusbuddy_results_index_2026-12-09.md)

## 本地如何判断

开始前在任务配置中写明目标、预期程序及标题关键词、站点及页面上下文、工作用手机 App，以及允许休息的 UTC 时段。同一浏览器和站点可以同时有工作和无关规则。标题条件比没有标题条件的通用规则更具体，同等规则冲突时保留未知。配置文件里的 `goal` 供本地查看，实际规则由这些明确的上下文条件驱动。

| 证据 | 融合中怎样使用 |
| --- | --- |
| Camera | 只读 C 已执行并采用的结果。相同帧上，可靠腕点与手机框的几何关系提供手机在手部附近的证据。Pose 和手部证据缺失时保留未知。物体存在或一次人体漏检无法触发判断。 |
| PC | 读取最近前台程序、标题和操作间隔。无键鼠输入时仍可结合人在画面、匹配的前台文档或网页推断可能正在阅读。 |
| Browser | 从同一 CSV 的 `source=browser` 行补齐标签页或侧栏语义。只有与 PC 当前同一浏览器前台时段对应时采用。PC 与 Browser 合成一个桌面使用依据，重复事件不增加票数。失焦或切换回原浏览器但无新标签事件时，旧标签依据失效。 |
| Phone | `opened` 或有效 `foreground_observed` 提供 App 上下文。锁屏优先，单独解锁不会恢复旧 App。被接收器拒绝或判过期的补报不采用。无新事件随寿命变为过期，明确断连和单纯缺少记录分别显示。 |

默认每 5 秒作一次判断。只使用窗口结束前已经到达的记录。Camera 证据最多 4 秒，PC 5 秒，Browser 12 秒。正式 Camera v1 和共用桌面 CSV 未单列发布时间时，以该日志的时间戳近似，无法从录制回放量化采集到发布的延迟。旧 Phone 文件只有主机接收时间，短期保留 12 秒。如果有可靠设备时间则最多保留 20 秒，已知延迟超过 5 秒的事件不用于行为推断。旧格式无法识别接收前积压的时间，因而只按接收时刻推断，并要求新手机报告配合手部证据才能持续为提醒计数。

每窗分别输出可能活动、任务关系、置信状态、四路健康状态和证据 ID。可能活动包括电脑交互、可能阅读、可能正在用手机、设备信号冲突、休息或缺少观测。任务关系有工作相关、可能无关、休息／离开和证据不足。App 未列入任务配置时，关系保持未知。相反的桌面和手机证据也保留未知。

提示标志要求连续三段完整窗口都有新的、相互支持的本地证据和明确的无关上下文。中途的工作证据、已知失焦或证据中断会清除累计。每段满足条件的连续活动只标记一次提示。判断模块写出 `alert`；实时入口可按这个标志播放一声本地短音。现有 Camera 确认对象的英音 `cosyvoice-english` 和中文 `c-bright` 仍走原来的启动配置。

## AI 处理边界

当本地有多个来源且至少一个来源有任务上下文，但它们仍无法得出任务关系时，复核器可以接收枚举化的活动、来源、匹配结论和临时证据编号。原图、音频、标题、域名、完整 URL、App 名、任务描述和凭据均在发送边界之外。重复的同类证据组合去重。

AI 返回结构化建议及对应编号，日志中恢复为本地证据 ID。建议单独记录，最终本地关系和提醒仍由规则决定。默认关闭。离线回放只支持 Mock 和模拟服务不可用。实时入口在明确授权后支持单次 Responses API 传输，可配置模型、次数及本轮估算预算。程序提前预留单次费用，达到预算时在终端提示。未授权、超时、不可用、输出无法验证或达到上限时，本地结果继续有效。超时请求的费用预留继续占用本轮额度。

## 运行与回放

从项目根目录运行。下面两条命令不打开任何设备或请求外部服务。

```powershell
py -3.12 scripts/run_focus_fusion.py demo --ai mock --mock-advice work_related
py -3.12 scripts/run_focus_fusion.py demo --ai mock-unavailable
```

新实验用 [示例任务配置](focus_task.example.json) 作为起点，把实际任务配置和供分析的采集快照放在本地 `data/`。正常 Camera 启动命令沿用 `py -3.12 scripts/start_camera_live.py --ai-verification local` 可记录本地先行证据；若授权使用原有视觉云复核，可沿用原有 C 开关。默认完全关闭验证的 Camera 启动不会产生正式 C 采用记录。现有 PC/Browser 和 Phone 启动命令也照常使用。

确认对应的采集日志写入完成后，用自己的文件路径和时间替换下例。复用闭合快照避免在 Windows 上占用采集器日志。正式 `camera_verification_v1_*.csv` 保存 C 当前已采用输出，配套 `camera_observations_v4_*.csv` 提供同帧腕点、Pose 和连接状态。若缺少配套文件仍可读采用结果，手部关系保持未知。研究模式可用 `--camera-format study`、`--camera` 指向 `raw_observations.jsonl`、`--camera-study-records` 指向同研究的 `observations.jsonl`。该模式按身份和像素哈希配对，并保留 C 发布时刻。

```powershell
py -3.12 scripts/run_focus_fusion.py replay `
  --profile data/Fusion/task.json `
  --camera data/Camera/cameraActivityDataCollection/verification/user_only/camera_verification_v1_2026-12-10.csv `
  --camera-observations data/Camera/cameraActivityDataCollection/camera_observations_v4_2026-12-10.csv `
  --timeline data/PC/activityTimeline/activity_timeline_2026-12-10.csv `
  --phone data/Phone/phoneAppActivityDataCollection/phone_activity_2026-12-10.csv `
  --start-utc 2026-12-10T12:00:00Z --end-utc 2026-12-10T12:01:00Z
```

单次回看用 `run` 替换 `replay`，用 `--lookback-seconds 60` 替换两个时间参数。`--timeline` 与 `--phone` 可重复指定 UTC 跨日文件。

每次生成独立的 `data/Fusion/task_relevance/focus_…/`。其中 `decisions.jsonl` 保存逐窗依据、规则版本、摄像头模型、AI 复核状态和提示标志；`run.json` 保存配置、输入 SHA-256 和汇总。旧的 Camera＋PC 对齐工具继续用于探索时序关联。本融合层复用了其 UTC 解析、证据窗口基础和快照校验。

## 实时提醒与长时间无操作

先用现有采集器启动所需来源。实时入口接受完整 CSV 路径或每日文件所在目录，在文件稳定时读入新证据。重复读入的证据按 ID 去重，迟到事件只能影响后续窗口。每个已发布窗口只记录一次，及时成立的 `alert` 才触发短音。Windows 上用 `--sound` 启用声音，用 Ctrl+C 或所配置的 `--stop-file` 停止；`--duration-seconds 0` 持续运行至停止。

```powershell
py -3.12 -X utf8 -B scripts/run_focus_live.py `
  --profile data/Fusion/task.json --timeline data/PC/activityTimeline `
  --phone data/Phone/phoneAppActivityDataCollection --sound --review-unknown --watch-profile
```

需要取用 Camera 时，添加 `--camera` 指向正式 C 验证 CSV 或每日目录，并用 `--camera-observations` 指向相配的观测 CSV 或目录。实时采纳会等待配对；明确断流可先作为健康事件处理。每轮结果保存在 `data/Fusion/live_monitor/focus_live_…/`，区分判断、提示播放状态和来源读取错误。默认在本机处理，Windows 音频在本机播放。

实时模式下，短时间无输入仍可判为可能阅读。如果键鼠连续至少 45 秒无操作，且手机没有给出明确的同帧使用证据，系统结合 Camera 判断。持续确认无人时可判为离席；仍看到人在场但无法判断活动时标为 `present_after_inactivity`，关系保留为证据不足。相机缺失时也保留未知。静坐、阅读、吃饭和发呆可能给出相近的观测，单凭人在或桌上有物品不会触发警报。

`--review-unknown` 会为持续有输入的未知上下文输出一次本地核对事件，也会对一段长时间无输入但人在场的情况输出一次核对。核对事件可由运行者询问参与者。`--watch-profile` 允许把确认的任务规则写回任务配置，修改后从新窗口重新累计。未知、离席和主动安排的休息都不触发分心音。浏览器只在有新且可信的元数据时参与；例如旧 Chrome 扩展在未切换的页面上可能没有及时刷新，系统会把过期上下文当作证据不足。

## 由用户反馈学习

SIOT Lecture 7 第 38 页的示意图从观察、选动作，到接收反馈和更新策略。FocusBuddy 对应的观测是四源合成的时间窗口，动作是安静、询问或提醒。用户确认的活动用于监督训练，用户对实际动作的「有帮助／无帮助」用于离线评估提醒策略。未回应的窗口保留未知，云端建议不会自动成为训练标签。 [SIOT Lecture 7 课程应用记录](../docs/camera_ai_value_study.md)

`scripts/run_focus_learning.py list --run <会话目录>` 列出窗口编号和判断。回想得起实际活动的连续片段可用 `feedback --run <会话目录> --from-window <起点> --window <终点> --label <work_related|possibly_unrelated|break_or_away> --feedback-dir <目录>` 确认。同一连续片段只标一次。有明确意见时，可用 `--usefulness helpful` 或 `--usefulness unhelpful` 单独评价终点窗口实际发生的动作。每条反馈另存，原始判断保留。

`train-activity --feedback-dir <目录> --output <新模型.json>` 至少需要同一任务的三个独立会话，最近会话留出验证。模型要求至少两个较早会话支持同一证据模式。证据冲突、只有人在场或缺少活动信号时保留未知。`evaluate-policy --run <会话一目录> --run <会话二目录> --feedback-dir <目录> --output <新报告.json>` 用反馈估计不同情形下动作是否有帮助，只对留出会话中真正发生且和策略建议一致的动作计分。没有反馈的窗口计入覆盖率的分母。训练产物可通过实时入口 `--local-model <新模型.json>` 加入候选输出，当前冻结的提醒判定仍独立运行。

Loopy 的语音确认也可通过 `train-activity --loopy-db data/Fusion/loopy_system/context_memory.sqlite --task-id study_robot_development --output <新模型.json>` 参与本地训练。训练读取用户明确确认过的相关性及对应观察窗口。活动原话保留在本地数据库。仅由程序推断或缺少相关性确认的回答继续作为活动记录。

实时入口可以添加 `--ai mock` 测试异步后备。获准复核的运行可使用 `--ai cloud --allow-cloud --model <模型ID> --input-usd-per-million <输入费率> --output-usd-per-million <输出费率> --max-usd <本轮预算> --max-review-calls <次数>`，复用已有环境变量密钥。仅在本地没有候选且有至少两路证据和已知任务上下文时发送枚举数据。同类请求在本轮去重，单个后台请求结束后写入 `semantic_reviews.jsonl`，绑定原窗口。标题、任务描述和画面并不传输。缺少可区分信息时，可发起本地澄清。复核意见不会追改实时判断或触发提示。

## 验收口径

合成演示包含同一浏览器同一站点上不同任务、短暂切换、无输入阅读、工作用手机、手机状态过期、两路冲突和模拟云不可用。另一段连续三个窗口的无关活动产生一次提示标志。真人验收应设定具体任务，按时间独立标注工作相关、无关、休息和无法判断，分别统计提醒误报、漏报和延迟，并比较本地与 AI 建议的独立价值。

已执行 199 项测试，其中 22 项为新增融合测试。Mock 演示共 10 窗，只在持续无关的第三窗产生提示。冲突窗口分别验证了成功建议与模拟服务不可用两种情形，两种结果都保持本地证据不足。另用合成正式 Camera CSV、共用 PC/Browser CSV 和 Phone CSV 完成 CLI 回放。以上运行未打开设备或发出真实 API 请求。 [Mock 审计日志](../data/Fusion/task_relevance/focus_fd0c2b8d678b4d5b/decisions.jsonl)
